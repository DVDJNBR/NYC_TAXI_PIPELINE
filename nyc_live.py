"""Les blocs animés du dashboard — ils vivent dans le navigateur, pas en Python.

Streamlit ne sait pas rejouer un cycle à l'écran : chaque image demanderait
un aller-retour serveur et une réexécution complète du script, soit deux ou
trois images par seconde avec un clignotement à chaque pas. Le temps
appartient donc au navigateur. Les données partent une fois, l'horloge tourne
en JavaScript, et Python n'est plus sollicité tant que le visiteur ne change
pas de page.

Quatre composants, quatre iframes de même origine :

    controls()  les boutons-panneaux, et l'horloge qui les accompagne
    city_map()  la carte à pics, hauteur des zones = mesure du pas
    profile()   le ruban qui défile, une barre par pas
    flows()     les flux entre arrondissements, à nœuds figés

Un seul composant tient l'horloge — `controls` — et publie l'état sur un
BroadcastChannel. Deux horloges indépendantes dériveraient l'une de l'autre
au bout de quelques secondes et la carte ne montrerait plus le pas affiché
sous le ruban.

L'état publié porte l'heure epoch du dernier changement de pas, pas une
position. Chaque composant en déduit sa propre phase entre deux pas et anime
en continu, à son rythme : le ruban glisse, les colonnes montent, sans que
personne n'ait à envoyer une image par trame.

Trois cycles, exclusifs :

    hour     24 pas, minuit -> minuit, tous jours confondus
    dow       7 pas, lundi -> dimanche, heures confondues
    month    12 pas, janvier -> décembre

Les valeurs sont des moyennes par heure du pas, calculées en amont par
scripts/J_build_cycles.py — un total brut ferait chuter novembre de moitié
pour la seule raison qu'il n'est observé qu'une fois sur la période, et
gonflerait chaque pas de l'année d'un facteur vingt-quatre parce qu'il porte
un mois entier. L'unité est donc la même sur les trois cycles, et un bloc de
la carte y vaut partout vingt courses à l'heure.

Transport : le binaire et les métadonnées sont servis depuis `static/`.
Streamlit renvoie le HTML des composants à chaque réexécution du script, et
des données embarquées repasseraient par la connexion à chaque clic.
"""

import json
import pathlib
import shutil
import uuid

import numpy as np
import pandas as pd
import streamlit as st

import nyc_theme
import nyc_zones

ROOT = pathlib.Path(__file__).resolve().parent
STATIC = ROOT / "static"
GEO = ROOT / "data" / "reference" / "taxi_zones.json"
# La maquette de la ville : 2 601 emprises de bâtiments avec leur hauteur de
# toit, tirées une fois du cadastre ouvert de New York. Aucun script du dépôt
# ne la reconstruit — c'est un export unique, pas un calcul — donc elle est
# versionnée comme les contours de zones et copiée telle quelle vers static/.
# Sans cette copie, le conteneur de production n'a pas de tours : le fichier
# n'existait que dans static/, qui est hors du dépôt.
CITY = ROOT / "data" / "reference" / "nyc_city.json"
# Tous les trajets zone à zone, pour le champ de courants de la carte.
FLOWS = ROOT / "data" / "reference" / "nyc_flows.json"
# Les fontes des plaques vivent dans assets/, qui est versionné et copié
# dans l'image ; static/ ne l'est ni l'un ni l'autre. Elles y étaient
# déposées à la main, donc présentes en local et absentes en production —
# deux 404 et des plaques en police système, sur la page déployée seulement.
FONTS = ROOT / "assets" / "fonts"
ZONE_CYCLE = ROOT / "data" / "aggregates" / "zone_cycle.parquet"
# La même table vue de la zone d'arrivée ; J l'écrit avec la première.
ZONE_CYCLE_IN = ROOT / "data" / "aggregates" / "zone_cycle_in.parquet"
OD_CYCLE = ROOT / "data" / "aggregates" / "od_cycle.parquet"
DUR_CYCLE = ROOT / "data" / "aggregates" / "dur_cycle.parquet"

CHANNEL = "nyc-live"


def _channel() -> str:
    """Nom du canal, propre à l'onglet.

    Un BroadcastChannel porte au-delà du document : deux onglets ouverts sur
    l'application se retrouvaient avec deux horloges maîtresses sur le même
    nom, chacune avançant le pas de l'autre. On voyait le ruban et la carte
    sauter d'un pas, et le cycle changer tout seul.

    La clé vit dans st.session_state, qui est propre à la session du
    navigateur : les cinq composants d'une même page partagent donc leur
    canal, et deux pages ne se parlent pas.
    """
    key = "_live_channel"
    if key not in st.session_state:
        st.session_state[key] = uuid.uuid4().hex[:8]
    return f"{CHANNEL}-{st.session_state[key]}"

# Deux mesures, pas trois. La distance moyenne a été retirée du sélecteur :
# elle ne variait que de x1,41 sur la journée, contre x10,7 pour les courses
# et x9,9 pour les revenus, et un dashboard dont le principe est que tout
# bouge au même pas accueille mal une mesure qui ne bouge pas. Elle était
# aussi la seule des trois à n'être pas une quantité mais une moyenne, ce
# qui lui valait un titre à part, une repondération dans le ruban et une
# unité de bloc à elle.
#
# Elle n'est pas perdue pour autant : le tableau de bord la porte toujours,
# au totalisateur du bloc des nombres, où une moyenne se lit bien. Ce qui
# disparaît est son panneau et son tiers de binaire — 92 ko.
MEASURES = ["trips", "revenue"]
COLUMNS = {"trips": "TOTAL_TRIPS", "revenue": "TOTAL_REVENUE"}

DOW_LABELS = ["Lundi", "Mardi", "Mercredi", "Jeudi", "Vendredi",
              "Samedi", "Dimanche"]
MONTH_LABELS = ["Janvier", "Février", "Mars", "Avril", "Mai", "Juin",
                "Juillet", "Août", "Septembre", "Octobre", "Novembre",
                "Décembre"]

# Le ruban écrit un libellé sous chaque barre, à quelques dizaines de pixels
# d'intervalle : « Mercredi » et « Septembre » s'y chevauchent. Les commandes,
# elles, gardent le nom entier — elles ont la place.
DOW_SHORT = ["Lun", "Mar", "Mer", "Jeu", "Ven", "Sam", "Dim"]
MONTH_SHORT = ["Jan", "Fév", "Mar", "Avr", "Mai", "Juin",
               "Juil", "Août", "Sep", "Oct", "Nov", "Déc"]

# Durée d'un pas, en millisecondes.
#
# La semaine a porté l'heure dans son pas un temps — 168 pas, un par heure de
# chaque journée — pour garder le cycle jour/nuit visible d'un lundi à un
# dimanche. Les trois boucles duraient alors 40,8 s, donc la semaine avançait
# par pas de 243 ms, et à ce rythme les instruments ne se lisaient plus : une
# aiguille qui change de place quatre fois par seconde est une vibration, pas
# une mesure. La semaine revient à sept pas, un par jour.
#
# Ce qui est perdu est dit ici : un pas de « mardi » moyenne ses vingt-quatre
# heures, donc le cycle jour/nuit n'apparaît plus dans ce cycle. Il reste
# entier dans le cycle de la journée, qui est fait pour lui.
#
# Le pas de la semaine est celui de la journée, 1 700 ms : c'est le rythme
# déjà éprouvé du cycle le plus regardé, et sept pas de 5 829 ms — ce qu'une
# boucle de 40,8 s aurait demandé — tiennent chaque jour à l'écran six
# secondes, ce qui n'avance plus. La boucle de la semaine fait donc 11,9 s
# contre 40,8 s pour les deux autres.
CYCLES = {
    "hour": {"steps": 24, "ms": 1700, "label": "Heure",
             "labels": [f"{h}h" for h in range(24)],
             "short": [f"{h}h" for h in range(24)]},
    "dow": {"steps": 7, "ms": 1700, "label": "Jour",
            "labels": DOW_LABELS, "short": DOW_SHORT},
    "month": {"steps": 12, "ms": 3400, "label": "Mois",
              "labels": MONTH_LABELS, "short": MONTH_SHORT},
}

# Zones trop rares pour porter une colonne : moins d'une course par jour en
# moyenne sur la période. Les garder allongerait le binaire sans rien ajouter.
MIN_TRIPS_PER_DAY = 1.0


def available() -> bool:
    return (GEO.exists() and ZONE_CYCLE.exists() and ZONE_CYCLE_IN.exists()
            and OD_CYCLE.exists()
            and DUR_CYCLE.exists())


# Numéro de forme du payload. Il entre dans la clé du cache : sans lui, un
# changement de structure ne serait pas vu tant que les agrégats ne sont pas
# reconstruits, et le composant lirait un fichier à l'ancien format.
PAYLOAD_VERSION = 22


@st.cache_data(show_spinner=False)
def _build(version: int, geo_mtime: float, zone_mtime: float,
           od_mtime: float, dur_mtime: float) -> dict:
    """Écrit les fichiers statiques et rend un résumé.

    Les dates de modification sont des arguments et non des lectures
    internes : elles font la clé du cache, qui s'invalide donc tout seul
    quand les agrégats sont reconstruits.

    Le cache de Streamlit ne vit qu'en mémoire : chaque redémarrage du
    conteneur refaisait ce calcul pour le premier visiteur. Un tampon posé à
    côté des fichiers garde la même clé sur disque ; s'il correspond, les
    fichiers déjà écrits sont repris tels quels.
    """
    # dur_mtime fait partie de la clé : il manquait, et reconstruire la seule
    # table des durées laissait donc le tampon valide et les fichiers périmés.
    key = {"version": version,
           "mtimes": [geo_mtime, zone_mtime, od_mtime, dur_mtime]}
    stamp = STATIC / "nyc_live.stamp.json"
    if stamp.exists() and (STATIC / "nyc_live.bin").exists() \
            and (STATIC / "nyc_live.json").exists():
        saved = json.loads(stamp.read_text())
        if saved.get("key") == key:
            return saved["summary"]
    summary = _compute()
    stamp.write_text(json.dumps({"key": key, "summary": summary}))
    return summary


def _compute() -> dict:
    geo = {z["id"]: z for z in json.loads(GEO.read_text())}
    zc = pd.read_parquet(ZONE_CYCLE)
    od = pd.read_parquet(OD_CYCLE)
    dur = pd.read_parquet(DUR_CYCLE)

    # Le volume d'une journée moyenne sert de filtre : c'est le cycle
    # horaire qui le porte, puisque ses 24 pas couvrent une journée entière.
    daily = zc[zc["SCOPE"] == "hour"].groupby("ZONE_ID")["TOTAL_TRIPS"].sum()
    kept = [int(z) for z in daily[daily >= MIN_TRIPS_PER_DAY].index if z in geo]

    blobs, scales = [], {}
    for scope, cycle in CYCLES.items():
        part = zc[(zc["SCOPE"] == scope) & (zc["ZONE_ID"].isin(kept))]
        scales[scope] = {}
        for key in MEASURES:
            grid = (part.pivot_table(index="ZONE_ID", columns="STEP",
                                     values=COLUMNS[key], aggfunc="sum")
                        .reindex(index=kept, columns=range(cycle["steps"]))
                        .fillna(0.0)
                        .to_numpy())
            packed, scale = _pack(grid)
            blobs.append(packed.tobytes())
            scales[scope][key] = scale

    STATIC.mkdir(exist_ok=True)
    (STATIC / "nyc_live.bin").write_bytes(b"".join(blobs))

    # Les mêmes séries que la ville, quartier par quartier de départ : un
    # clic sur un quartier fait parler les cadrans et le ruban de lui seul.
    area_of = nyc_zones.areas()
    zc_area = zc["ZONE_ID"].map(area_of)
    by_area = {a: _city(zc[zc_area == a], od[od["PU_AREA"] == a])
               for a in nyc_zones.AREAS}
    # Les mêmes, vues de l'arrivée : le bouton « arrivées » du ruban fait
    # parler les cadrans et les immeubles des courses qui entrent dans le
    # quartier. Les immeubles n'ont besoin que de la journée par mesure.
    zi = pd.read_parquet(ZONE_CYCLE_IN)
    zi_area = zi["ZONE_ID"].map(area_of)
    by_area_in = {a: _city(zi[zi_area == a], od[od["DO_AREA"] == a])
                  for a in nyc_zones.AREAS}
    zi_hour = zi[zi["SCOPE"] == "hour"]
    profile_in = {
        a: {m: [round(float(x), 3) for x in
                zi_hour[zi_area[zi_hour.index] == a].groupby("STEP")[col].sum()
                       .reindex(range(24)).fillna(0.0)]
            for m, col in COLUMNS.items()}
        for a in nyc_zones.AREAS}

    meta = {
        "zones": [
            {"id": z, "name": geo[z]["name"], "borough": geo[z]["borough"],
             "area": area_of.get(z),
             "lon": geo[z]["lon"], "lat": geo[z]["lat"],
             "polygon": _outer_ring(geo[z]["geometry"])}
            for z in kept
        ],
        "measures": MEASURES,
        "cycles": {k: {**v, "scales": scales[k]} for k, v in CYCLES.items()},
        "city": _city(zc, od),
        "cityByArea": by_area,
        "cityByAreaIn": by_area_in,
        "profileIn": profile_in,
        "dur": _dur(dur),
        "flows": _flows(od),
        "areas": nyc_zones.AREAS,
        "areaColors": nyc_zones.AREA_COLORS,
    }
    (STATIC / "nyc_live.json").write_text(json.dumps(meta, separators=(",", ":")))
    return {"zones": len(kept),
            "bin_ko": (STATIC / "nyc_live.bin").stat().st_size // 1024,
            "json_ko": (STATIC / "nyc_live.json").stat().st_size // 1024}


# Colonnes de zone_cycle.parquet dont le bloc des nombres a besoin, et que
# scripts/J_build_cycles.py écrit depuis la version 5 du payload.
CITY_COLUMNS = ["TOTAL_TRIPS", "TOTAL_REVENUE", "TRIPS_PAX", "PAX_SOLO",
                "PAX_DUO", "PAX_TRIO", "TRIPS_PAY", "PAY_TIP", "PAY_CARD",
                "PAY_CASH", "SUM_MINUTES", "MILES"]

# Nombre de bacs de dur_cycle.parquet, qui doit valoir DUR_BINS du script J.
# Il sert à réindexer : un pas dont un bac est vide n'a pas de ligne dans le
# Parquet, et la case attend un tableau de longueur fixe.
DUR_BINS = 31


def _air(od: pd.DataFrame, scope: str, steps: int) -> dict:
    """Les deux parts des courses d'aéroport, en pourcentage du pas.

    Mesurées sur od_cycle et non sur zone_cycle : celui-ci ne connaît que la
    zone de départ, et c'est justement la dissymétrie des deux sens qui fait
    l'intérêt de la case. Les départs vers un aéroport se massent à 4 h et
    5 h — 13,6 % des courses à 5 h contre 0,05 % à minuit — tandis que les
    retours d'aéroport se répartissent sur la journée avec deux bosses,
    16 h et 23 h. Les deux parts culminent donc aux antipodes de l'horloge.

    Les quelques courses d'un aéroport à un autre sont comptées au départ :
    elles existent, elles doivent tomber d'un côté, et elles partent bien
    d'un aéroport. Les deux parts et leur complément font ainsi 100 % sans
    reste.

    Aucune course n'est exclue : contrairement au nombre de passagers et au
    moyen de paiement, la zone de départ et celle d'arrivée sont renseignées
    partout. Cette case n'a donc pas de base à déclarer.
    """
    air = list(nyc_zones.AIRPORT_AREAS)
    part = od[od["SCOPE"] == scope]
    pu, do = part["PU_AREA"].isin(air), part["DO_AREA"].isin(air)
    g = part.assign(
        FROM=part["TOTAL_TRIPS"].where(pu, 0.0),
        TO=part["TOTAL_TRIPS"].where(do & ~pu, 0.0),
    ).groupby("STEP")[["TOTAL_TRIPS", "FROM", "TO"]].sum()
    g = g.reindex(range(steps)).fillna(0.0)
    tot = g["TOTAL_TRIPS"].replace(0.0, np.nan)
    return {"fromair": g["FROM"] / tot * 100, "toair": g["TO"] / tot * 100}


def _city(zc: pd.DataFrame, od: pd.DataFrame) -> dict:
    """Les séries de la ville entière, un tableau par pas et par mesure.

    Le binaire porte une grille par zone et par mesure : c'est ce qu'il faut
    à la carte, qui extrude chaque zone. Le bloc des nombres, lui, ne lit
    jamais une zone — il somme la ville. Faire voyager six grilles de plus
    pour n'en lire que les totaux doublerait le binaire ; ces séries-là font
    quelques centaines de nombres et tiennent en clair dans le JSON.

    Les rapports sont faits ici et non dans le navigateur parce qu'ils
    pèsent sur les numérateurs : une part se calcule sur la somme des
    courses, jamais sur la moyenne des parts de zones — sans quoi une zone
    de trois courses compterait autant que Midtown.
    """
    missing = [c for c in CITY_COLUMNS if c != "MILES" and c not in zc.columns]
    if missing:
        raise RuntimeError(
            "zone_cycle.parquet est d'une version antérieure : "
            + ", ".join(missing) + " manquent. "
            "Relancer scripts/J_build_cycles.py."
        )
    out = {}
    # « all » est la période entière en un seul pas : les vingt-quatre heures
    # de la journée type sommées, puis les mêmes rapports. Les cadrans le
    # lisent depuis qu'ils ne suivent plus l'horloge.
    steps = [(k, v["steps"]) for k, v in CYCLES.items()] + [("all", 1)]
    for scope, n in steps:
        if scope == "all":
            part = zc[zc["SCOPE"] == "hour"].assign(SCOPE="all", STEP=0)
            od_s = od[od["SCOPE"] == "hour"].assign(SCOPE="all", STEP=0)
        else:
            part, od_s = zc[zc["SCOPE"] == scope], od
        # Les milles parcourus, zone par zone, avant de sommer : AVG_DISTANCE
        # est une moyenne, et une somme de moyennes ne veut rien dire.
        part = part.assign(MILES=part["AVG_DISTANCE"] * part["TOTAL_TRIPS"])
        g = (part.groupby("STEP")[CITY_COLUMNS].sum()
                 .reindex(range(n)).fillna(0.0))
        pax = g["TRIPS_PAX"].replace(0.0, np.nan)
        pay = g["TRIPS_PAY"].replace(0.0, np.nan)
        trips = g["TOTAL_TRIPS"].replace(0.0, np.nan)
        hours = (g["SUM_MINUTES"] / 60.0).replace(0.0, np.nan)
        miles = g["MILES"].replace(0.0, np.nan)
        # Deux dénominateurs, et non TOTAL_TRIPS : les courses sans
        # passenger_count et celles sans moyen de paiement déclaré sont les
        # mêmes 15,66 % de lignes, et leur taux suit l'heure — 9,9 % à 16 h,
        # 39,6 % à 4 h. Au dénominateur, elles feraient raconter leurs trous
        # aux deux cases plutôt que les passagers et les paiements.
        series = {
            "solo": g["PAX_SOLO"] / pax * 100,
            "duo": g["PAX_DUO"] / pax * 100,
            "trio": g["PAX_TRIO"] / pax * 100,
            "tip": g["PAY_TIP"] / pay * 100,
            "card": g["PAY_CARD"] / pay * 100,
            "cash": g["PAY_CASH"] / pay * 100,
            "mph": g["MILES"] / hours,
            "dur": g["SUM_MINUTES"] / trips,
            "dist": g["MILES"] / trips,
            # La part des courses sur laquelle la répartition des passagers
            # est calculée. Elle est affichée sous la case, et elle bouge
            # autant que ce qu'elle qualifie : 60 % des courses déclarent un
            # passager à 4 h, 90 % à 16 h. Sans elle, « 85,7 % seul » ne dit
            # pas sur combien de courses il porte.
            #
            # Les trois parts de paiement et leur base restent calculées
            # bien qu'aucune case ne les lise depuis la version 8 : elles
            # font quelques centaines d'octets, et c'est le seul endroit du
            # projet où l'on sait que payment_type = 0 et passenger_count
            # vide sont exactement les mêmes 15,66 % de lignes.
            "paxbase": g["TRIPS_PAX"] / trips * 100,
            "paybase": g["TRIPS_PAY"] / trips * 100,
            # Le prix du mile : les dollars encaissés divisés par les milles
            # parcourus, et non la moyenne des prix du mile de chaque zone.
            # Il raconte l'embouteillage, parce que le compteur facture au
            # temps dès que le taxi ralentit — 5,83 $ le mile à 5 h quand la
            # ville est vide, 9,37 $ à 18 h quand elle est bloquée. Son
            # corollaire est qu'il suit la vitesse de très près, r = -0,94
            # sur l'heure : les deux vont donc dans la même case, en miroir,
            # au lieu d'en occuper deux à dire la même chose.
            "mile": g["TOTAL_REVENUE"] / miles,
        }
        series.update(_air(od_s, scope, n))
        out[scope] = {k: [round(float(x), 4) for x in v.fillna(0.0)]
                      for k, v in series.items()}
    return out


def _dur(dur: pd.DataFrame) -> dict:
    """La distribution des durées, un tableau de parts par pas.

    En pourcentage des courses du pas et non en comptes : la case compare la
    forme d'un pas à la forme moyenne du cycle, et deux pas n'ont pas le même
    volume — 739 courses à 4 h contre 7 939 à 18 h. En comptes, la case ne
    montrerait que l'affluence, qui est déjà tout l'histogramme.

    Les bacs vides n'ont pas de ligne dans le Parquet : d'où la réindexation
    sur les 31 bacs, sans laquelle un tableau court décalerait la courbe.
    """
    out = {}
    for scope, cycle in CYCLES.items():
        part = dur[dur["SCOPE"] == scope]
        grid = (part.pivot_table(index="STEP", columns="BIN",
                                 values="TOTAL_TRIPS", aggfunc="sum")
                    .reindex(index=range(cycle["steps"]),
                             columns=range(DUR_BINS))
                    .fillna(0.0)
                    # En flottants : les comptes sortent du Parquet en
                    # entiers, et la division en place refuserait d'y écrire
                    # un rapport.
                    .to_numpy(dtype=float))
        total = grid.sum(axis=1, keepdims=True)
        share = np.divide(grid * 100.0, total, out=np.zeros_like(grid),
                          where=total > 0)
        out[scope] = [[round(float(x), 3) for x in row] for row in share]
    return out


def _pack(grid: np.ndarray) -> tuple:
    """Grille de flottants vers entiers 16 bits, et son échelle.

    L'échelle est prise sur le maximum observé : la mesure occupe toute
    l'amplitude des 16 bits et aucune valeur n'est écrêtée. Un flottant
    pèserait quatre fois plus pour une précision dont une colonne extrudée
    n'a aucun usage.
    """
    top = float(np.nanmax(grid)) if grid.size else 0.0
    scale = top / 65_535 if top > 0 else 1.0
    return np.rint(np.nan_to_num(grid) / scale).astype("<u2"), scale


def _flows(od: pd.DataFrame) -> dict:
    """Flux entre secteurs, en clair : quelques milliers de nombres.

    Assez petit pour voyager en JSON. Les flux internes à un secteur sont
    gardés ici — c'est le composant qui décidera de les montrer ou non, et
    ils servent au total de chaque nœud.

    Chaque liaison porte deux séries : `v`, le nombre de courses du pas, et
    `m`, le temps de trajet. La médiane et non la moyenne : la distribution
    des durées penche à droite, et une poignée de courses prises dans un
    bouchon — ou un compteur oublié une heure — déplace la moyenne d'une
    liaison entière sans décrire aucun trajet réel. Sur Airports -> Midtown
    à 8 h, la moyenne dit 51,3 min et la médiane 47,9.

    Un pas sans course n'a pas de ligne dans le Parquet, donc pas de durée.
    La série est alors prolongée par la valeur voisine : un trou vaut mieux
    rempli par le temps de l'heure d'avant que par un zéro, qui ferait
    passer la liaison pour instantanée.
    """
    out = {}
    valid = set(nyc_zones.AREAS)
    od = od[od["PU_AREA"].isin(valid) & od["DO_AREA"].isin(valid)]
    for scope, cycle in CYCLES.items():
        part = od[od["SCOPE"] == scope]
        rows = []
        for (pu, do), g in part.groupby(["PU_AREA", "DO_AREA"]):
            g = g.set_index("STEP")
            series = (g["TOTAL_TRIPS"].reindex(range(cycle["steps"]))
                                      .fillna(0.0))
            if series.sum() < 1:
                continue
            mins = (g["MED_MINUTES"].reindex(range(cycle["steps"]))
                                    .ffill().bfill().fillna(0.0))
            rows.append({"s": pu, "t": do,
                         "v": [round(float(x), 1) for x in series],
                         "m": [round(float(x), 1) for x in mins]})
        out[scope] = rows
    return out


def _outer_ring(geometry: dict) -> list:
    """L'anneau extérieur le plus étendu d'une géométrie.

    Plusieurs zones sont des MultiPolygon — Staten Island et les Rockaways
    traînent des îlots. Une colonne extrudée se pose sur une surface : on
    garde la plus grande et on laisse les îlots, puisqu'une zone ne porte
    qu'une valeur de toute façon.
    """
    if geometry["type"] == "Polygon":
        rings = [geometry["coordinates"][0]]
    else:
        rings = [poly[0] for poly in geometry["coordinates"]]
    return max(rings, key=len)


def meta() -> dict:
    _serve_city()
    _serve_fonts()
    return _build(PAYLOAD_VERSION, GEO.stat().st_mtime,
                  ZONE_CYCLE.stat().st_mtime, OD_CYCLE.stat().st_mtime,
                  DUR_CYCLE.stat().st_mtime)


def _stamp() -> str:
    """Empreinte des fichiers statiques, à coller en fin d'URL.

    Les trois fichiers que le composant télécharge gardent le même nom d'une
    version à l'autre. Le navigateur sert donc son exemplaire en cache à du
    code neuf — et un recalcul des agrégats ne se voit pas, même après un
    rechargement forcé, parce que l'iframe est une page à part et que son
    cache ne suit pas toujours celui de la page hôte.

    Le nom reste le même, l'adresse change : la taille des trois fichiers
    suffit à distinguer deux calculs, et ne coûte aucune lecture.
    """
    try:
        n = [(STATIC / f).stat().st_size
             for f in ("nyc_live.json", "nyc_live.bin", "nyc_city.json")]
    except OSError:
        return "0"
    return format(n[0] * 1000003 ^ n[1] * 10007 ^ n[2], "x")[-8:]


def _serve_fonts() -> None:
    """Pose les fontes des plaques dans static/fonts/, si elles manquent.

    Le conteneur recrée static/ à chaque démarrage et n'a pas forcément de
    réseau sortant : la fonte doit venir de l'image, pas d'un CDN.
    """
    if not FONTS.is_dir():
        return
    out = STATIC / "fonts"
    out.mkdir(parents=True, exist_ok=True)
    for src in FONTS.iterdir():
        dst = out / src.name
        if not dst.exists() or dst.stat().st_size != src.stat().st_size:
            shutil.copyfile(src, dst)


def _serve_city() -> None:
    """Pose la maquette de ville dans static/, si elle n'y est pas déjà.

    Hors du cache de _build : la copie ne dépend d'aucun agrégat, et laissée
    dedans elle n'avait lieu qu'au premier calcul. Un processus au cache
    chaud dont static/ vient d'être recréé se retrouvait alors sans tours.
    """
    for src in (CITY, FLOWS):
        if not src.exists():
            continue
        out = STATIC / src.name
        if out.exists() and out.stat().st_size == src.stat().st_size:
            continue
        STATIC.mkdir(exist_ok=True)
        shutil.copyfile(src, out)


# ---------------------------------------------------------------------------
# Rendu des composants
# ---------------------------------------------------------------------------
def _cfg(**extra) -> str:
    p = nyc_theme.palette()
    return json.dumps({
        "channel": _channel(),
        "mode": nyc_theme.mode(),
        "stamp": _stamp(),
        "colors": {
            "bg": p["BG_PAGE"], "ink": p["TEXT_LIGHT"], "dim": p["TEXT_DIM"],
            "rule": p["RULE"], "accent": p["ACCENT"], "panel": p["BG_PANEL"],
            "brick": p["BRICK"],
            "muted": p["BAR_MUTED"],
        },
        **extra,
    })


def _html(body: str, cfg: str) -> str:
    return _SHELL.replace("__CFG__", cfg).replace("__BODY__", body)


def _head(title: str, hint: str = "", **extra) -> dict:
    return {"title": title, "hint": hint, **extra}


def controls(height: int = 160, scope: str = "hour",
             measure: str = "trips") -> None:
    """Les boutons-panneaux et l'horloge du dashboard."""
    meta()
    st.iframe(
        _html(_controls_body(), _cfg(scope=scope, measure=measure)),
        height=height,
    )


def kpis(height: int = 160) -> None:
    """Quatre cadrans sur la période entière."""
    meta()
    st.iframe(_html(_KPIS, _cfg()), height=height)


# Angle de vue de la carte. Le centre et l'échelle, eux, ne sont pas fixés
# ici : le composant les calcule sur l'emprise réelle des zones et sur la
# taille du bloc. Une valeur en dur se décrochait dès que la grille changeait
# de proportions — la ville sortait du cadre ou flottait au milieu du noir.
VIEW = {"pitch": 50, "bearing": -18}


# L'échelle des durées. Un seul bleu, du plus clair au plus sombre, et non
# le vert-ambre-rouge des autres blocs.
#
# Le feu tricolore dit un jugement : vert bon, rouge mauvais. Une durée de
# trajet n'est ni bonne ni mauvaise — trente minutes pour aller à JFK n'est
# pas une faute, c'est une distance. Une teinte unique qui s'assombrit dit
# ce qu'il faut : plus c'est foncé, plus c'est loin en temps.
#
# Le bleu et pas une autre teinte : la ville est brune et grise, le taxi est
# jaune, et le bleu est le seul froid qui ne touche à rien de ce qui est
# déjà pris. Le violet était le candidat suivant ; il tire vers le gris de
# la maquette dès qu'on le désature.
_TIME_RAMP = {
    "dark": ["#a8d8f0", "#4e92c8", "#1f4f86"],
    "light": ["#8fc1e3", "#3b7fb5", "#123f72"],
}


def _ramp() -> list:
    return list(_TIME_RAMP[nyc_theme.mode()])


def city_map(height: int = 460, title: str = "", hint: str = "") -> None:
    """La carte à pics. Hauteur et couleur suivent la mesure du pas."""
    meta()
    # Le titre se pose sur le sol de la carte, pas sur la page : il prend donc
    # l'encre de ce sol — claire sur la ville de nuit, sombre sur celle de jour.
    head = (_head(title, hint, ink="#f2efe6", dim="rgba(242,239,230,0.62)")
            if nyc_theme.mode() == "dark" else
            _head(title, hint, ink="#1b1b1f", dim="rgba(27,27,31,0.58)"))
    st.iframe(_html(_MAP, _cfg(view=VIEW, head=head)), height=height)


def taxi_city(height: int = 460, title: str = "",
              hint: str = "", legend: bool = False) -> None:
    """La maquette de New York, et le temps de trajet depuis un secteur.

    Les tours posent le sol et ne portent aucune donnée : elles situent. Ce
    qui porte la donnée est le sol, coloré par le temps qu'il faut pour
    l'atteindre, et les huit itinéraires qui en partent.

    Elle a montré les flux pendant plusieurs versions, un taxi par course.
    Le Sankey d'à côté montrait les mêmes flux : deux dessins qui disent la
    même chose font croire à deux mesures. Ce que la carte sait faire et que
    lui ne peut pas est la géographie du temps.
    """
    meta()
    head = (_head(title, hint, ink="#f2efe6", dim="rgba(242,239,230,0.62)")
            if nyc_theme.mode() == "dark" else
            _head(title, hint, ink="#1b1b1f", dim="rgba(27,27,31,0.58)"))
    st.iframe(_html(_CITY, _cfg(head=head, legend=legend, ramp=_ramp())),
              height=height)


def profile(height: int = 240, title: str = "", hint: str = "") -> None:
    """Le ruban des vingt-quatre heures, figé."""
    meta()
    st.iframe(_html(_PROFILE, _cfg(head=_head(title, hint))), height=height)


def flows(height: int = 300, title: str = "", hint: str = "",
          legend: bool = False) -> None:
    """Les flux entre arrondissements, sur la période entière."""
    meta()
    st.iframe(
        _html(_FLOWS, _cfg(head=_head(title, hint), legend=legend)),
        height=height)


# ---------------------------------------------------------------------------
# Socle commun à tous les composants : chargement du payload, canal, horloge.
# ---------------------------------------------------------------------------
_SHELL = r"""
<!doctype html>
<meta charset="utf-8">
<style>
  html, body { margin: 0; height: 100%; overflow: hidden;
               font-family: "Source Sans Pro", system-ui, sans-serif;
               -webkit-font-smoothing: antialiased; }
  #load { position: absolute; inset: 0; display: flex; align-items: center;
          justify-content: center; font-size: 0.8rem; }
  #tip { position: absolute; pointer-events: none; padding: 7px 10px;
         border-radius: 4px; font-size: 0.76rem; line-height: 1.45;
         opacity: 0; transition: opacity 0.12s; white-space: nowrap;
         z-index: 9; }
  /* Le titre de chaque bloc vit dans son iframe et non dans la page : les
     hauteurs d'iframe sont fixes, et un titre posé par Streamlit au-dessus
     ajouterait une marge différente selon le bloc, donc deux colonnes qui ne
     s'alignent plus. Posé en surimpression, il ne prend aucune place dans la
     mise en page et laisse le dessin occuper toute la surface. */
  #head { position: absolute; left: 0; top: 0; right: 0; z-index: 8;
          pointer-events: none; line-height: 1.3; }
  /* Même style que l'intitulé des KPI (.k-lab) : un seul registre de titre
     sur toute la page. */
  #head b { display: block; font-size: 0.64rem; font-weight: 400;
            letter-spacing: 0.09em; text-transform: uppercase; }
  #head i { display: block; font-size: 0.58rem; font-style: normal; opacity: 0.8;
            margin-top: 1px; }
  /* La légende vit au bas de l'iframe, en surimpression, pour la même
     raison que le titre. Les deux blocs du bas portent la même : ce sont
     les mêmes secteurs dans les mêmes couleurs, et c'est elle qui fait que
     la carte et le ruban se lisent ensemble. */
  #legend { position: absolute; left: 0; right: 0; bottom: 0; z-index: 8;
            pointer-events: none; display: flex; flex-wrap: wrap;
            gap: 2px 11px; font-size: 0.66rem; line-height: 1.3; }
  #legend span { display: inline-flex; align-items: center; gap: 5px;
                 white-space: nowrap; }
  #legend i { width: 8px; height: 8px; border-radius: 2px;
              flex: 0 0 auto; }
  /* La légende de la carte. */
  #legend.key { display: block; left: 8px; right: auto; bottom: 8px;
                padding: 3px 6px; border-radius: 3px; font-size: 8px;
                line-height: 1; }
  .key p { margin: 0; display: flex; align-items: center; height: 12px;
           white-space: nowrap; }
  /* Une colonne pour les pictogrammes. */
  .key u { display: flex; align-items: center; gap: 3px; width: 22px;
           margin-right: 6px; text-decoration: none; }
  .key small { display: inline; margin: 0 0 0 4px; white-space: nowrap;
               font-size: 8px; line-height: 1.35; opacity: 0.8;
               }
  .kf { overflow: hidden; }
  .kf g { animation: kf 1.6s linear infinite; }
  @keyframes kf { from { transform: translateX(-12px); } to { transform: translateX(26px); } }
  @media (prefers-reduced-motion: reduce) {
    .kf g { animation: none; transform: translateX(8px); }
  }
</style>
<div id="load">…</div>
<div id="head"></div>
<div id="legend"></div>
<div id="tip"></div>
<script>
const CFG = __CFG__;
const C = CFG.colors;
document.body.style.background = C.bg;
document.body.style.color = C.ink;
document.getElementById("load").style.color = C.dim;

/* Hauteur réservée au titre, que chaque composant retire de sa surface utile.
   Mesurée et non fixée : la phrase d'aide se replie sur deux ou trois lignes
   selon la largeur du bloc, et une valeur en dur faisait passer le dessin
   sous le texte dès que le bloc rétrécissait. */
let HEAD = 0;
const HEAD_EL = document.getElementById("head");
let headMeasure = () => {};
(function () {
  if (!CFG.head || !CFG.head.title) { HEAD_EL.remove(); return; }
  HEAD_EL.innerHTML = "<b>" + CFG.head.title + "</b>"
              + (CFG.head.hint ? "<i>" + CFG.head.hint + "</i>" : "");
  HEAD_EL.querySelector("b").style.color = CFG.head.dim || C.dim;
  const hint = HEAD_EL.querySelector("i");
  if (hint) { hint.style.color = CFG.head.dim || C.dim; }
  headMeasure = () => { HEAD = HEAD_EL.offsetHeight + 8; };
  headMeasure();
  window.addEventListener("resize", headMeasure);
})();

/* Réécrit le titre d'un bloc. Un bloc dont le dessin change de mesure ou de
   cycle change aussi de sujet : un titre figé y devient faux, et le ruban
   annonçait « le volume » même quand on avait allumé les dollars.

   La hauteur est reprise après coup : un titre plus long se replie sur deux
   lignes, et le dessin doit alors descendre d'autant. */
function headTitle(text) {
  const b = HEAD_EL.querySelector && HEAD_EL.querySelector("b");
  if (!b || b.textContent === text) { return; }
  b.textContent = text;
  headMeasure();
}

/* Ce que porte l'axe des ordonnées, mesure par mesure, et rien de plus. Le
   titre ne dit pas quel cycle tourne : « une journée type » nommait une
   lecture du dessin, pas ce qui y est mesuré, et le cycle se lit déjà sur
   le sélecteur juste en dessous et sur les étiquettes de l'axe.

   « par heure » est vrai sur les trois cycles, et c'est un acquis du
   builder, pas une approximation : J_build_cycles.py divise par le nombre
   d'occurrences du pas fois le nombre d'heures qu'il couvre, donc un pas de
   mois est ramené à l'heure comme un pas d'heure. La ville fait 743 à 7 981
   courses/h sur la journée et 4 151 à 5 305 sur l'année : deux amplitudes
   différentes, une seule unité.

   Les deux mesures sont des quantités horaires, donc elles partagent la
   même phrase d'unité. C'est ce qui reste après le retrait de la distance,
   qui était une moyenne et cassait la règle. */
const MEASURE_TITLE = { trips: "Courses par heure",
                        revenue: "Revenus par heure ($)" };

/* Pendant de HEAD, en bas. La légende se replie sur une, deux ou trois
   lignes selon la largeur du bloc, donc sa hauteur se mesure. Pas `FOOT` :
   la maquette de ville nomme déjà ainsi l'empreinte au sol de ses tours, et
   deux déclarations du même nom au premier niveau du script faisaient
   tomber le composant entier. */
let LEGH = 0, FARSEEN = [], SI_AT = null, EWR_AT = null;
const LEG_EL = document.getElementById("legend");

function drawLegend() {
  /* La carte écrit sa propre légende (timeKey) : la liste des secteurs
     s'affichait sous elle le temps du chargement. */
  if (typeof timeKey === "function") { return; }
  if (!CFG.legend || !META.areas) { LEG_EL.remove(); return; }
  LEG_EL.innerHTML = META.areas.map(n =>
    '<span><i style="background:' + (META.areaColors[n] || C.dim)
    + '"></i>' + n + "</span>").join("");
  LEG_EL.style.color = (CFG.head && CFG.head.dim) || C.dim;
  const measure = () => { LEGH = LEG_EL.offsetHeight + 8; };
  measure();
  window.addEventListener("resize", measure);
}

const TIP = document.getElementById("tip");
TIP.style.background = C.panel;
TIP.style.border = "1px solid " + C.rule;
TIP.style.color = C.ink;

function tipAt(x, y, html) {
  if (!html) { TIP.style.opacity = 0; return; }
  TIP.innerHTML = html;
  TIP.style.left = Math.min(x + 14, window.innerWidth - TIP.offsetWidth - 8) + "px";
  TIP.style.top = Math.min(y + 14, window.innerHeight - TIP.offsetHeight - 8) + "px";
  TIP.style.opacity = 1;
}

const FR = n => Math.round(n).toLocaleString("fr-FR");
function fmt(v, measure) {
  if (measure === "revenue") { return "$" + FR(v); }
  return FR(v) + " courses";
}
const MEASURE_LABEL = { trips: "Courses", revenue: "Revenus" };

/* Ordre d'affichage des trois mesures, découplé de META.measures — qui est
   l'ordre physique du binaire et ne peut pas bouger sans le réécrire.
   Courses passe en dernier : c'est la mesure par défaut, mais le ruban juste
   au-dessus la montre déjà barre par barre, donc elle n'a pas besoin de la
   place où l'œil arrive d'abord. */
const MEASURE_ORDER = ["revenue", "trips"];
function measuresInOrder() {
  const known = MEASURE_ORDER.filter(k => META.measures.indexOf(k) >= 0);
  return known.concat(META.measures.filter(k => MEASURE_ORDER.indexOf(k) < 0));
}

/* L'iframe est servie en srcdoc : son URL de base ne mène nulle part et une
   requête relative échouerait. La page hôte est de même origine, on y lit
   l'adresse des fichiers statiques. */
function staticBase() {
  try {
    const l = window.parent.location;
    return l.origin + l.pathname.replace(/\/$/, "") + "/app/static/";
  } catch (e) { return "/app/static/"; }
}

/* Les fichiers gardent leur nom, l'adresse porte l'empreinte du calcul :
   deux versions ont deux URL, et le navigateur ne peut plus servir
   l'ancienne. Sans cela, un recalcul des agrégats restait invisible
   derrière le cache, et du code neuf lisait des données périmées. */
function staticUrl(name) {
  const v = CFG.stamp || "";
  return staticBase() + name + (v ? "?v=" + v : "");
}

let META = null, BIN = null, Z = 0, READY = false;
/* Table des séries : SERIES[cycle][mesure] est un Uint16Array de Z x pas,
   rangé zone par zone. L'ordre de lecture suit celui de l'écriture côté
   Python — cycles dans l'ordre du dictionnaire, mesures dans l'ordre de la
   liste. */
const SERIES = {};

/* État partagé. `at` est l'heure epoch du dernier changement de pas : chaque
   composant en déduit sa phase et anime en continu sans recevoir une image
   par trame. Date.now() et non performance.now(), dont l'origine diffère
   d'une iframe à l'autre. */
/* La boucle démarre arrêtée si le système demande moins de mouvement.
   WCAG 2.2.2 « Pause, Stop, Hide » est déjà tenu par le bouton des
   commandes, et le bouton reste la réponse exigée : la préférence ne le
   remplace pas. Mais l'inverse est vrai aussi. Les trois cycles tournent
   40,8 s en boucle sans fin, bien au-delà des cinq secondes du critère ;
   quelqu'un qui a posé la préférence au niveau du système ne devrait pas
   avoir à désarmer cinq iframes à la main à chaque visite. Il voit donc le
   premier pas, à l'arrêt, et part de là.

   Chaque iframe fait la lecture pour son compte et toutes tombent d'accord,
   la préférence étant la même pour toute la page. */
const CALM = typeof matchMedia === "function"
  && matchMedia("(prefers-reduced-motion: reduce)").matches;

let S = { scope: "hour", measure: "trips", step: 0, playing: !CALM,
          at: Date.now() };

const channel = new BroadcastChannel(CFG.channel);

/* Le quartier choisi, commun à toutes les iframes. Aucun d'entrée : le
   panneau « Zone » dit « Toutes », et chaque iframe part de la ville entière
   sans attendre qu'une autre le lui dise. Un clic sur le Sankey, la carte
   ou le panneau le change partout ; null revient à la ville entière. */
let ZONE = null;
function setZone(z) {
  ZONE = z || null;
  channel.postMessage({ type: "zone", zone: ZONE });
  if (READY && typeof onZone === "function") { onZone(); }
}
channel.addEventListener("message", e => {
  const m = e.data;
  if (!m || m.type !== "zone") { return; }
  ZONE = m.zone || null;
  if (READY && typeof onZone === "function") { onZone(); }
});
/* Le quartier survolé, sur le Sankey ou la carte. Il passe avant le
   quartier choisi pour les compteurs, le temps du survol, puis rend la main. */
let HOVERZ = null;
channel.addEventListener("message", e => {
  const m = e.data;
  if (!m || m.type !== "hover" || (m.zone || null) === HOVERZ) { return; }
  HOVERZ = m.zone || null;
  if (READY && typeof onHoverZone === "function") { onHoverZone(); }
});
/* Les séries de ville du quartier survolé ou choisi, ou de la ville entière. */
function cityOf() {
  const z = HOVERZ || ZONE;
  const by = S && S.dir === "in" ? META.cityByAreaIn : META.cityByArea;
  return (z && by && by[z]) || META.city;
}

function phase() {
  if (!S.playing) { return 0; }
  const ms = META.cycles[S.scope].ms;
  return Math.max(0, Math.min(1, (Date.now() - S.at) / ms));
}

function stepsOf(scope) { return META.cycles[scope].steps; }

function value(z, step, scope, measure) {
  const n = stepsOf(scope);
  return SERIES[scope][measure][z * n + ((step % n) + n) % n];
}

function scaled(z, step, scope, measure) {
  return value(z, step, scope, measure) * META.cycles[scope].scales[measure];
}

async function load() {
  META = await (await fetch(staticUrl("nyc_live.json"))).json();
  BIN = await (await fetch(staticUrl("nyc_live.bin"))).arrayBuffer();
  Z = META.zones.length;
  let offset = 0;
  for (const scope of Object.keys(META.cycles)) {
    SERIES[scope] = {};
    const n = META.cycles[scope].steps;
    /* Plus de maximum ni de minimum relevés ici : ils ne servaient qu'à
       l'échelle relative de la carte, que les blocs ont remplacée. C'était
       un balayage de toutes les séries à chaque chargement de chacune des
       cinq iframes — 332 640 entiers, cinq fois, pour rien. */
    for (const m of META.measures) {
      SERIES[scope][m] = new Uint16Array(BIN, offset, Z * n);
      offset += Z * n * 2;
    }
  }
  drawLegend();
  READY = true;
  const el = document.getElementById("load");
  if (el) { el.remove(); }
}

channel.onmessage = e => {
  const m = e.data;
  if (!m || m.from === "state") { return; }
  if (m.type === "state") {
    S = m.state;
    /* Le payload peut n'être pas encore là : le premier dessin aura lieu
       dans boot(), avec le dernier état reçu. La garde porte sur READY et
       non sur META, qui est posé avant que les séries ne soient découpées —
       un état reçu entre les deux faisait lire un tableau inexistant. */
    if (READY && typeof onState === "function") { onState(); }
  }
};

/* `load` et non `DOMContentLoaded` : le corps du composant peut tirer une
   bibliothèque externe, et boot() ne doit pas partir avant qu'elle soit là. */
const ready = new Promise(r => {
  if (document.readyState === "complete") { r(); }
  else { window.addEventListener("load", r); }
});

Promise.all([load(), ready]).then(() => {
  if (typeof boot === "function") { boot(); }
  /* Un composant qui arrive après les autres ne connaît pas l'état courant :
     il le demande, le maître de l'horloge le republie. */
  channel.postMessage({ type: "hello" });
}).catch(err => {
  /* La console d'abord : une fois le voile de chargement retiré, un échec
     de boot() ne laisserait aucune trace visible. */
  console.error("composant", err);
  const el = document.getElementById("load");
  if (el) { el.textContent = "Indisponible : " + err.message; }
});
</script>
__BODY__
"""

# ---------------------------------------------------------------------------
# Composant 1 — les boutons-panneaux, et l'horloge
# ---------------------------------------------------------------------------
def _controls_body() -> str:
    """Les deux panneaux-menus du dashboard, et l'horloge.

    « Zone » choisit le secteur de départ, et tout le dashboard se filtre
    dessus. « Mesure » choisit ce que comptent le ruban et la carte : des
    courses ou des dollars, par heure. Chacun est un panneau de voie rapide
    qui s'ouvre en menu : la flèche montre la droite quand il est fermé et
    tourne vers le bas quand la liste s'ouvre. La liste a le même cadre et
    le même rayon que le panneau.

    La nuit, le panneau est vert, sous deux sources posées au-dessus qu'on
    ne voit pas : seule leur lumière tombe sur la face. Le jour, c'est la
    plaque blanche, sous une lumière de ciel inégale.

    Le cycle reste à l'heure : le choix heure/jour/mois a été retiré avec la
    ligne de commandes.
    """
    dark = nyc_theme.materials()["mode"] == "dark"
    p = nyc_theme.palette()
    if dark:
        face = ("background: linear-gradient(180deg,#0a7049,#00573a 60%,#004a31);"
                " box-shadow: inset 0 0 0 3px #004a31, inset 0 0 0 5px #f4f6f4,"
                " 0 1px 0 #002a1c, 0 8px 18px rgba(0,0,0,.55);")
        menu_bg = ("background: linear-gradient(180deg,#00573a,#004a31);"
                   " box-shadow: inset 0 0 0 3px #004a31,"
                   " inset 0 0 0 5px #f4f6f4, 0 12px 26px rgba(0,0,0,.7);")
        ink, hover, chosen, bar = "#f4f6f4", "#0a7049", "#00603f", "#ffa62b"
        shade = "linear-gradient(180deg,transparent 40%,rgba(0,0,0,.34))"
        light = ("radial-gradient(22% 96% at 27% -4%,rgba(255,238,206,.8),"
                 "rgba(255,238,206,.26) 46%,transparent 84%),"
                 "radial-gradient(22% 96% at 73% -4%,rgba(255,238,206,.8),"
                 "rgba(255,238,206,.26) 46%,transparent 84%)")
        blend, glow = "screen", "0 0 6px rgba(255,238,206,.3)"
    else:
        white = ("background: linear-gradient(170deg,#f6f6f3 0%,#ecebe7 55%,"
                 "#e1dfd9 100%); box-shadow: inset 0 0 0 3px #fff,"
                 " inset 0 0 0 5px #3a3a42, .5px 1px 1px hsl(32 26% 14% / .44),"
                 " 1px 2px 2px hsl(32 30% 14% / .26),"
                 " 2px 4px 4px hsl(32 34% 14% / .18),"
                 " 4px 8px 8px hsl(32 38% 14% / .11);")
        face = menu_bg = white
        ink, hover, chosen, bar = "#3a3a42", "#ebe9e4", "#e2dfd8", "#f08c00"
        shade = ("linear-gradient(180deg,transparent 52%,rgba(70,56,40,.1)),"
                 "radial-gradient(90% 70% at 100% 100%,rgba(70,56,40,.07),"
                 "transparent 70%)")
        light = ("linear-gradient(115deg,transparent 18%,rgba(255,255,255,.25) 30%,"
                 "rgba(255,255,255,.06) 44%,transparent 58%),"
                 "radial-gradient(70% 90% at 12% -10%,rgba(255,255,255,.85),"
                 "transparent 62%),"
                 "linear-gradient(180deg,rgba(214,228,242,.22),transparent 40%)")
        blend, glow = "normal", "none"

    return (
        f"""
<style>
  /* Le fond reste transparent : la liste déroulée agrandit l'iframe
     par-dessus le ruban, et le ruban doit rester visible autour. */
  html, body {{ background: transparent !important; overflow: visible; }}
  #wrap {{ position: absolute; left: 0; right: 0; top: 0; height: {CONTROLS_H}px;
          display: flex; align-items: center; gap: 30px; padding: 0 2px; }}
  .pair {{ position: relative; display: flex; align-items: center; gap: 10px; }}
  #zone, #measure {{ position: relative; }}
  .ttl {{ font-size: 0.64rem; letter-spacing: 0.09em; text-transform: uppercase;
         color: {p['TEXT_DIM']}; white-space: nowrap; }}
  #clock {{ margin-left: auto; display: flex; align-items: center; gap: 10px; }}
  #play {{ font: inherit; font-size: 0.72rem; cursor: pointer; width: 30px;
          padding: 5px 0; border-radius: 3px; background: {p['BG_PANEL']};
          color: {p['TEXT_LIGHT']}; border: 1px solid {p['RULE']}; }}
  .sign {{ position: relative; width: 184px; padding: 0; border: 0;
          background: none; cursor: pointer; text-align: left; color: {ink};
          font-family: Overpass, "Arial Narrow", sans-serif; }}
  .sign:focus-visible {{ outline: 2px solid {bar}; outline-offset: 4px; }}
  .face {{ position: relative; display: flex; align-items: center; gap: 8px;
          border-radius: 7px; padding: 10px 9px 8px 12px; {face} }}
  .face::before, .face::after {{ content: ""; position: absolute; inset: 0;
          border-radius: 7px; pointer-events: none; }}
  .face::before {{ background: {shade}; }}
  .face::after {{ background: {light}; mix-blend-mode: {blend};
                 transition: filter .25s; }}
  .sign:hover .face::after {{ filter: brightness(1.2); }}
  .word {{ position: relative; z-index: 1; flex: 1 1 auto; font-weight: 800;
          font-size: 14px; letter-spacing: .06em; text-transform: uppercase;
          line-height: 1.1; white-space: nowrap; text-shadow: {glow}; }}
  .arrow {{ position: relative; z-index: 1; flex: 0 0 22px; width: 22px;
           height: 22px; fill: {ink};
           transition: transform .28s cubic-bezier(.3,.7,.3,1); }}
  .sign[aria-expanded=true] .arrow {{ transform: rotate(90deg); }}
  .sign:hover:not([aria-expanded=true]) .arrow {{ transform: translateX(3px); }}
  .menu {{ position: absolute; z-index: 5; left: 0; top: calc(100% + 8px);
          box-sizing: border-box; width: 184px; padding: 8px;
          border-radius: 7px; {menu_bg}
          transform-origin: top; animation: drop .18s ease-out; }}
  .menu[hidden] {{ display: none; }}
  @keyframes drop {{ from {{ opacity: 0; transform: scaleY(.9); }}
                    to {{ opacity: 1; transform: none; }} }}
  .menu button {{ display: flex; align-items: center;
                 justify-content: space-between; width: 100%; border: 0;
                 background: none; color: {ink}; cursor: pointer;
                 font: 600 12px/1 Overpass, sans-serif; letter-spacing: .07em;
                 text-transform: uppercase; padding: 6px 9px;
                 border-radius: 4px; text-align: left; }}
  .menu button:hover, .menu button:focus-visible {{ background: {hover};
                                                    outline: none; }}
  .menu button[aria-selected=true] {{ background: {chosen};
                                     box-shadow: inset 3px 0 0 {bar}; }}
  .menu svg {{ width: 14px; height: 14px; fill: {ink}; }}
  @media (prefers-reduced-motion: reduce) {{
    .arrow, .face::after {{ transition: none; }} .menu {{ animation: none; }} }}
</style>
<div id="wrap">
  <div class="pair"><span class="ttl">Zone :</span><div id="zone"></div></div>
  <div class="pair"><span class="ttl">Mesure :</span><div id="measure"></div></div>
  <div id="clock"><button id="play"></button></div>
</div>
"""
        + _CONTROLS_JS.replace("__H__", str(CONTROLS_H))
    )


# Hauteur de la ligne des panneaux, fermés. L'iframe s'agrandit quand une
# liste s'ouvre, puis revient à cette hauteur.
CONTROLS_H = 60

_CONTROLS_JS = r"""
<script>
/* La police des plaques. Overpass est une interprétation libre des alphabets
   FHWA Series — le « Highway Gothic » des panneaux routiers américains. Elle
   est servie depuis static/fonts/, pas depuis un CDN : le conteneur n'a pas
   forcément de réseau sortant, et une plaque qui retombe en police système
   perd ce qui la fait reconnaître comme plaque. Licence SIL OFL 1.1, texte
   dans static/fonts/OFL-Overpass.txt.

   Chargée par l'API FontFace et non par une règle @font-face : l'adresse des
   fichiers statiques n'est connue qu'à l'exécution — l'iframe est servie en
   srcdoc et n'a pas d'URL de base utilisable. Les fontes ajoutées au registre
   du document valent aussi dans les racines fantômes. */
(function loadPlateFont() {
  if (!window.FontFace || !document.fonts) { return; }
  const base = staticBase() + "fonts/";
  /* Deux sous-ensembles : le latin de base, et l'étendu pour les accents des
     trois langues de l'interface. Le navigateur ne télécharge l'étendu que
     s'il rencontre un caractère qui s'y trouve. */
  const subsets = [
    ["overpass-latin.woff2", "U+0000-00FF, U+0131, U+0152-0153, U+02BB-02BC,"
      + " U+02C6, U+02DA, U+02DC, U+0304, U+0308, U+0329, U+2000-206F,"
      + " U+20AC, U+2122, U+2191, U+2193, U+2212, U+2215, U+FEFF, U+FFFD"],
    ["overpass-latin-ext.woff2", "U+0100-02BA, U+02BD-02C5, U+02C7-02CC,"
      + " U+02CE-02D7, U+02DD-02FF, U+0304, U+0308, U+0329, U+1D00-1DBF,"
      + " U+1E00-1E9F, U+1EF2-1EFF, U+2020, U+20A0-20AB, U+20AD-20C0,"
      + " U+2113, U+2C60-2C7F, U+A720-A7FF"],
  ];
  for (const [file, range] of subsets) {
    try {
      const f = new FontFace("Overpass", "url(" + base + file + ")",
                             { weight: "400 800", unicodeRange: range,
                               display: "swap" });
      f.load().then(x => document.fonts.add(x)).catch(() => {});
    } catch (e) { /* une plaque en police système reste lisible */ }
  }
})();

const ARROW_D = "M1 9.4h11V4L23 12l-11 8v-5.4H1z";
const MEASURE_SIGN = { trips: "Courses / h", revenue: "Revenus $ / h" };
const esc = t => String(t).replace(/&/g, "&amp;").replace(/</g, "&lt;");
let OPEN = null;
let timer = null;

/* Un panneau et sa liste. `items` est une liste de [valeur, mot]. */
function signHtml(key, items, value) {
  const word = (items.find(it => it[0] === value) || items[0])[1];
  const open = OPEN === key;
  return '<button class="sign" aria-haspopup="listbox" aria-expanded="' + open
    + '" aria-label="' + esc(word) + '"><span class="face"><span class="word">'
    + esc(word) + '</span><svg class="arrow" viewBox="0 0 24 24"'
    + ' aria-hidden="true"><path d="' + ARROW_D + '"/></svg></span></button>'
    + '<div class="menu" role="listbox"' + (open ? "" : " hidden") + ">"
    + items.map((it, i) => '<button role="option" data-i="' + i
      + '" aria-selected="' + (it[0] === value) + '"><span>' + esc(it[1])
      + "</span>" + (it[0] === value ? '<svg viewBox="0 0 24 24"><path d="'
      + ARROW_D + '"/></svg>' : "") + "</button>").join("")
    + "</div>";
}

function mount(id, key, items, value, choose) {
  const box = document.getElementById(id);
  box.innerHTML = signHtml(key, items, value);
  box.querySelector(".sign").onclick = e => {
    e.stopPropagation();
    OPEN = OPEN === key ? null : key;
    paint();
  };
  box.querySelectorAll(".menu button").forEach(b => b.onclick = e => {
    e.stopPropagation();
    OPEN = null;
    choose(items[+b.dataset.i][0]);
    paint();
  });
}

/* L'iframe a la hauteur de la ligne fermée. Une liste ouverte l'agrandit
   par-dessus le ruban, sans pousser la page : la case qui la porte garde
   sa hauteur, l'iframe déborde. */
function fitFrame() {
  const f = window.frameElement;
  if (!f) { return; }
  const menu = document.querySelector(".menu:not([hidden])");
  /* offsetHeight et non le rectangle : la liste s'ouvre en s'étirant, et le
     rectangle mesuré au départ de l'animation la coupait en bas. */
  const h = menu ? Math.ceil(menu.parentElement.getBoundingClientRect().bottom)
                   + 8 + menu.offsetHeight + 24
                 : __H__;
  const box = f.parentElement;
  if (box) {
    box.style.height = "__H__px";
    box.style.overflow = "visible";
    box.style.position = "relative";
    box.style.zIndex = menu ? "50" : "";
  }
  f.style.height = h + "px";
  f.style.position = "relative";
}

function paint() {
  const zones = [[null, "Toutes"]].concat(META.areas.map(a => [a, a]));
  mount("zone", "zone", zones, ZONE, z => setZone(z));
  const ms = META.measures.map(m => [m, MEASURE_SIGN[m] || m]);
  mount("measure", "measure", ms, S.measure, m => {
    S.measure = m;
    publish();
  });
  document.getElementById("play").textContent = S.playing ? "❚❚" : "▶";
  fitFrame();
}

function onZone() { paint(); }

function publish() {
  channel.postMessage({ type: "state", state: S });
  paint();
  schedule();
}

/* Le maître de l'horloge : il ne dessine rien en continu, il ne fait
   qu'avancer le pas. Les autres interpolent. */
function schedule() {
  clearTimeout(timer);
  if (!S.playing) { return; }
  timer = setTimeout(() => {
    S.step = (S.step + 1) % stepsOf(S.scope);
    S.at = Date.now();
    publish();
  }, META.cycles[S.scope].ms);
}

function boot() {
  S.scope = "hour"; S.measure = CFG.measure;
  S.playing = false; S.hour = null; S.dir = "out";
  document.getElementById("play").onclick = () => {
    S.playing = !S.playing;
    S.at = Date.now();
    publish();
  };
  document.addEventListener("click", () => {
    if (OPEN) { OPEN = null; paint(); }
  });
  document.addEventListener("keydown", e => {
    if (e.key === "Escape" && OPEN) { OPEN = null; paint(); }
  });
  publish();
}

channel.addEventListener("message", e => {
  if (!e.data || !META) { return; }
  if (e.data.type === "hello") { publish(); }
  /* Une heure choisie sur les immeubles : tout le dashboard la prend.
     null rend la journée entière. */
  if (e.data.type === "hour") {
    S.hour = e.data.hour;
    publish();
  }
  /* Le sens regardé pour la zone choisie : ses départs ou ses arrivées. */
  if (e.data.type === "dir") {
    S.dir = e.data.dir === "in" ? "in" : "out";
    publish();
  }
  if (e.data.type === "seek") {
    const n = stepsOf(S.scope);
    S.step = ((e.data.step % n) + n) % n;
    S.at = Date.now();
    publish();
  }
});
</script>
"""

# ---------------------------------------------------------------------------
# Composant 1 bis — les deux cadrans du pas courant
# ---------------------------------------------------------------------------
_KPIS = r"""
<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<style>
  /* La planche de bord, en quatre quartiers :

       1 vitesse    2 tarif
       3 passagers  4 distance

     L'ordre est celui du regard d'un conducteur : le compteur de vitesse
     devant lui, le taximètre à sa droite sur la console, le volant sous le
     compteur, l'écran du GPS sous le taximètre. Chaque case est un objet de
     l'habitacle à sa place, et non une case de tableau.

     Deux colonnes et non une : les quatre objets sont compacts — un cadran,
     un afficheur, un demi-volant, un écran — et empilés sur une colonne ils
     n'auraient eu que soixante pixels de haut chacun. */
  #grid { position: absolute; inset: 0; display: grid;
          grid-template-columns: 1fr 1fr; grid-template-rows: 1fr 1fr;
          gap: 6px 16px; }
  /* Trois rangs : le titre, le dessin, le sous-titre. Les quatre cases les
     posent aux mêmes hauteurs, donc les titres des deux cases d'un même rang
     s'alignent — en pile centrée, ils flottaient chacun selon la hauteur de
     son dessin. Et le dessin est centré dans sa case au lieu d'être collé à
     gauche : un instrument est au milieu de son cadran de bord. */
  /* Deux rangs : le titre, le dessin. Le sous-titre est parti — il disait la
     moyenne du cycle, le dollar par mile, la base de la répartition. Trois
     phrases de onze pixels sous quatre instruments : chacune cassait la
     lecture de celui qu'elle légendait, et aucune ne se lisait. Les quatre
     cases se lisent maintenant comme quatre cadrans.

     Ce que la base des passagers disait — 15,7 % des courses ne déclarent
     rien — n'est plus dit nulle part dans le bloc. C'est le prix du silence,
     et il est assumé : la répartition est juste, c'est son assiette qui est
     partielle. */
  .kpi { display: grid; grid-template-rows: auto 1fr;
         justify-items: center; align-items: center;
         min-width: 0; text-align: center; }

  /* Quatre traits et non deux : deux traits entiers se croiseraient au
     milieu, et une croix est un cadre. Quatre segments qui s'arrêtent avant
     le centre séparent sans enfermer. Chacun s'éteint à ses deux bouts —
     un trait net aurait été une règle, pas une séparation. */
  .sep { position: absolute; pointer-events: none; }
  .sep.v { width: 1px; left: 50%; }
  .sep.h { height: 1px; }
  .sep.v1 { top: 7%; height: 36%; }
  .sep.v2 { top: 57%; height: 36%; }
  .sep.h1 { top: 50%; left: 5%; width: 40%; }
  .sep.h2 { top: 50%; left: 55%; width: 40%; }
  .k-lab { font-size: 0.64rem; letter-spacing: 0.09em;
           text-transform: uppercase; }
  .k-val { font-size: 1.15rem; font-weight: 600; line-height: 1.25;
           font-variant-numeric: tabular-nums; }
  .k-wide { display: flex; align-items: center; gap: 11px; min-width: 0; }

  /* La répartition des passagers : le volant, vu comme on le voit en
     conduisant — la moitié haute de la jante, le moyeu coupé par le bas du
     cadre. Un volant entier posé au milieu d'une case est une roue ; coupé
     par le bas, c'est un volant.

     Deux parts et non trois : « un passager » contre « deux et plus ». À
     trois, les deux petites prenaient 14 % et 6 % de la jante, soit un arc de
     25 et un de 11 degrés sur un demi-tour — trop court pour porter un dessin
     au-dessus de lui. Les séries des deux et des trois-et-plus sont sommées
     ici. */
  .k-wheel { position: relative; flex: 0 0 auto;
             width: 200px; height: 100px; }
  .k-3d  { position: absolute; left: 0; top: 0; width: 200px; height: 100px;
           z-index: 1; }
  .k-rim { position: absolute; left: 0; top: 0; width: 200px; height: 100px;
           z-index: 2; }
  /* L'étiquette d'une part : le dessin des passagers, et dessous la part en
     pour cent. Elle est posée au milieu angulaire de son arc, sur une
     ellipse hors de la jante — une ellipse et non un cercle, la case étant
     deux fois plus large que haute, et un rayon constant sortait du cadre en
     haut et en bas.

     Elle suit sa part : quand l'arc tourne, l'étiquette tourne avec lui, sur
     la même durée. En HTML et non en SVG, parce qu'une transition sur un
     `transform` d'élément HTML est tenue par tous les navigateurs quand
     celle d'un noeud SVG ne l'est pas partout. */
  .k-wheel .tag { position: absolute; left: 0; top: 0;
                  display: flex; flex-direction: column; align-items: center;
                  gap: 1px; line-height: 1.1; white-space: nowrap;
                  transition: transform var(--arc, 0.42s) cubic-bezier(0, 0, 0.3, 1); }
  .k-wheel .kt { display: flex; align-items: flex-end; gap: 1px; }
  .k-wheel .fig { width: 7px; height: 10px; fill: currentColor;
                  flex: 0 0 auto; }
  .k-wheel .plus { font-weight: 700; font-size: 0.72rem; margin-left: 1px; }
  .k-wheel .kv { font-size: 0.72rem; font-weight: 700;
                 font-variant-numeric: tabular-nums; }

  /* Le cadran de vitesse — un compteur de voiture, aiguille au centre et
     course de 240 degrés, pas un demi-cercle. Graduations à l'intérieur de
     l'arc, les deux bornes du cycle chiffrées en pied de cadran, et un
     repère fin sur la moyenne du cycle : sans lui, l'aiguille dit une
     vitesse mais pas si elle est haute.

     Comme l'anneau, le remplissage est un dasharray et l'aiguille une
     rotation : le navigateur interpole les deux, aucune boucle
     d'animation en JavaScript ne s'en occupe. */
  /* Le cadran et le volant font 200 px de large pour 72 et 64 de dessin :
     leurs axes tombent alors au même endroit, à 100 px du bord de la case, et
     les deux instruments sont sur une colonne. Le reste de la largeur est la
     place des étiquettes, qui sortent du cercle des deux côtés. */
  .k-dial { flex: 0 0 auto; width: 200px; height: 96px; }
  .k-dial .ndl { transition: transform var(--arc, 0.42s) cubic-bezier(0, 0, 0.3, 1); }
  /* L'écran à cristaux liquides du cadran. L'encre #1f3413 est relevée au
     pixel sur la photo de référence : un olive très sombre, jamais un noir.
     Les segments éteints sont la même encre à onze pour cent, ce qui est
     leur contraste réel sur un afficheur rétro-éclairé. L'annonciateur est
     du texte plat, comme le sin et le cos d'une calculatrice.

     Ces trois règles ne suivent pas le thème : un afficheur vert est vert
     le jour comme la nuit. */
  .k-dial .seg-on { fill: #1f3413; }
  .k-dial .seg-off { fill: #1f3413; opacity: 0.11; }
  .k-dial .lcd-ann { fill: #1f3413; opacity: 0.78; font-size: 3.4px;
                     font-weight: 500; letter-spacing: 0.12em; }
  /* Les nombres d'un cadran de voiture sont gros : ils sont la graduation,
     les traits ne sont que leur subdivision. À 10,5 px pour un cadran de 80
     de diamètre, ils faisaient une légende ; à 12,5, ils font le cadran.

     Et il y en a un tous les cinq et non tous les dix. Un compteur de série
     en porte une douzaine sur sa course — 0 à 240 par 20 — là où trois
     nombres sur 240 degrés laissaient le cadran vide entre eux. */
  /* Les nombres tiennent leur propre couronne, à 28 du centre, et non plus
     le pied des graduations. Tant qu'ils étaient posés sur les traits, les
     deux se gênaient : il fallait les faire gros pour qu'ils se détachent,
     et gros ils mangeaient la graduation. Séparés, ils peuvent être fins. */
  .k-dial .bound { font-size: 10px; font-weight: 700;
                   letter-spacing: -0.02em;
                   font-variant-numeric: tabular-nums; }

  /* Le taximètre, relevé sur l'appareil de référence et non deviné.

     Les couleurs sont échantillonnées sur la photo : les chiffres sont
     blancs #ffffff, les étiquettes d'un cyan vif #70d5ff, et la vitre est un
     gris moyen — médiane #888888 à gauche, #9c9c9c à droite, donc un
     dégradé. Pas de jaune nulle part : c'était mon invention.

     Le contraste de l'objet réel est faible et c'est voulu, puisque la vitre
     est une glace : le blanc sur ce gris donne 3,1 à 3,9 contre 1, et le
     cyan 2,2 à 2,6. Les chiffres font 38 px en grand et 20 px en petit, donc
     au-dessus de 18,66 px où le minimum tombe à 3 contre 1 : ils passent.
     Les étiquettes, non — elles sont sous le seuil, comme sur l'appareil.
     C'est un écart assumé, choisi pour ressembler à l'objet, et aucune
     étiquette ne porte de chiffre.

     Pas de boîtier et pas de contour : la vitre seule, posée sur la case.
     Le bloc porte déjà quatre instruments, et un cadre de plus autour de
     celui-ci en faisait un objet rapporté.

     La vitre est un gris moyen — #969696 à #868686 — et les chiffres tirent
     sur le jaune chaud, #fff2c4. Le contraste vaut alors 2,7 à 3,2 contre 1,
     donc au seuil des grands caractères, que les deux tailles de chiffres
     dépassent. À #b0b0b0, la vitre claire d'un premier essai, les mêmes
     chiffres tombaient à 1,9 : c'est le gris de la vitre qui tient la
     lisibilité, pas la couleur des chiffres. */
  /* L'étiquette est un bleu sombre et non le cyan vif de l'appareil : sur
     cette vitre grise, #1f8fc4 tombait à 1,0 contre 1 — exactement la
     clarté du fond, donc invisible. Le même bleu assombri tient 3,3 à 4,0. */
  .k-seg { --s-lit: #fff2c4; --s-off: rgb(255 255 255 / 0.15);
           --s-lab: #0a3a57; }
  /* Le look rétroviseur — la glace grise et les chiffres jaune pâle — est
     celui du thème clair. De nuit l'instrument redevient ce qu'il est dans
     une voiture : un afficheur rouge sur du verre noir. Le rouge-orangé est
     celui des compteurs montés au rétroviseur, et il ne sert qu'ici et à
     l'aiguille du compteur de vitesse. */
  .k-seg.night { --s-lit: #ff4326; --s-off: #3a1a12; --s-lab: #8d7a6c; }
  .k-seg .m-win { background: linear-gradient(170deg, #969696 0%,
                                              #868686 100%);
                  border-radius: 6px; padding: 6px 13px 5px;
                  display: flex; flex-direction: column;
                  align-items: center; gap: 2px; }
  .k-seg.night .m-win { background: linear-gradient(170deg, #16100e 0%,
                                                    #0b0807 100%); }
  .k-seg .m-seg { display: block; height: 38px; }
  .k-seg .m-sm { display: block; height: 20px; }
  .k-seg .off { fill: var(--s-off); }
  /* Les chiffres débordent un peu sur la vitre, comme sur l'appareil. */
  .k-seg .lit { fill: var(--s-lit);
                filter: drop-shadow(0 0 3px rgb(255 242 196 / 0.45)); }
  .k-seg.night .lit { filter: drop-shadow(0 0 6px rgb(255 67 38 / 0.3)); }
  /* La disposition de l'appareil : l'étiquette du grand nombre est à sa
     gauche, celles des petits sont dessous. Ce n'est pas un caprice de
     copiste — un nombre de tête se lit de gauche à droite avec son nom
     devant, et deux nombres côte à côte ont besoin que leur nom soit
     exactement sous eux pour ne pas s'échanger. */
  .k-seg .m-top { display: flex; align-items: center; gap: 8px; }
  .k-seg .m-row { display: flex; align-items: flex-start; gap: 16px; }
  .k-seg .m-one { display: flex; flex-direction: column; align-items: center;
                  gap: 1px; }
  .k-seg .lb { font-size: 0.54rem; font-weight: 700; letter-spacing: 0.05em;
               text-transform: uppercase; color: var(--s-lab);
               white-space: nowrap; }

  /* L'écran de navigation : une maquette de quartier new-yorkais vue depuis
     l'avenue, et par-dessus un panneau de verre qui porte les deux nombres.

     La boussole est partie. Elle encodait la distance dans son cap, ce qui
     demandait de savoir qu'un cap était une distance ; et une rose des vents
     n'est pas ce qu'on regarde dans un taxi, c'est un écran. La distance est
     maintenant dans le panneau, en chiffres, et dans la longueur du ruban
     d'itinéraire, qui court d'autant plus loin devant que la course est
     longue.

     La maquette est blanche dans les deux thèmes, comme le volant est noir
     dans les deux : c'est un objet de l'habitacle, pas une surface de la
     page. */
  .k-nav { position: relative; flex: 0 0 auto; width: 200px; height: 112px;
           border-radius: 7px; overflow: hidden; }
  .k-nav canvas { display: block; width: 100%; height: 100%; }
  /* Le panneau de verre. Le flou d'arrière-plan est ce qui le fait flotter :
     sans lui, c'est une boîte posée sur une image, et le fond repasse alors
     en opaque — mieux vaut perdre l'effet que la lisibilité. */
  .k-stack { position: absolute; left: 6px; top: 6px; width: 92px;
             border-radius: 8px; overflow: hidden;
             backdrop-filter: blur(9px) saturate(1.1);
             -webkit-backdrop-filter: blur(9px) saturate(1.1); }
  .k-stack .row { display: flex; align-items: center; gap: 6px;
                  padding: 5px 7px; }
  .k-stack svg { flex: none; width: 12px; height: 12px; fill: none;
                 stroke-width: 1.8; stroke-linecap: round;
                 stroke-linejoin: round; }
  .k-stack .v { font-size: 0.8rem; font-weight: 700; line-height: 1.05;
                letter-spacing: -0.02em;
                font-variant-numeric: tabular-nums; white-space: nowrap; }
  .k-stack .v i { font-style: normal; font-size: 0.5rem; font-weight: 600;
                  margin-left: 2px; }
  .k-stack .k { font-size: 0.5rem; font-weight: 500; letter-spacing: 0.06em;
                text-transform: uppercase; line-height: 1.3; }

  /* Le cadran. Le chiffre n'orbite plus autour de l'aiguille : il est dans
     l'écran à cristaux liquides posé sous l'axe. Un nombre qui tourne autour
     d'un cadran est une trouvaille ; un nombre dans une fenêtre est ce qu'on
     lit sur un compteur. */
  .k-gauge { position: relative; width: 200px; height: 96px; }

  /* Le repère de la part tourne avec elle, comme l'aiguille du compteur
     tourne avec la vitesse. C'est un attribut de présentation SVG, donc la
     transition le prend. */
  .k-rim .pt { transition: transform var(--arc, 0.42s) cubic-bezier(0, 0, 0.3, 1); }

  @media (prefers-reduced-motion: reduce) {
      .k-rim .pt, .k-wheel .tag,
      .k-dial .ndl { transition: none; } }
  /* Chaque valeur est une case où deux textes se superposent, le sortant et
     l'entrant : ils occupent la même ligne et se croisent sur place. Un seul
     élément qu'on vide puis remplit laisserait une case vide entre les deux,
     et c'est ce trou qui se voit, pas le changement. */
  .k-lab, .k-val { display: grid; min-width: 0; }
  .k-lab > span, .k-val > span {
      grid-area: 1 / 1; min-width: 0;
      white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
      transition: opacity 0.22s ease, transform 0.22s ease; }
  /* Le sortant monte, l'entrant vient d'en dessous : le même sens que le
     ruban, où le passé file et l'à-venir arrive. */
  .k-lab > span.out, .k-val > span.out {
      opacity: 0; transform: translateY(-0.3em); }
  .k-lab > span.in, .k-val > span.in {
      opacity: 0; transform: translateY(0.3em); }
  @media (prefers-reduced-motion: reduce) {
      .k-lab > span, .k-val > span { transition: opacity 0.22s ease; }
      .k-lab > span.out, .k-val > span.out,
      .k-lab > span.in, .k-val > span.in { transform: none; } }
</style>
<div id="grid"></div>
<script>
/* Un nombre va à l'autre en comptant, il ne se fond pas. Deux pas voisins
   sont voisins en valeur — 4 454 courses puis 5 065, jamais 2 000 puis
   20 000 — et un compteur rend cette proximité lisible : on voit la pente,
   pas seulement l'arrivée. C'est la même interpolation que la carte et le
   ruban, qui montent et glissent entre deux pas ; les nombres s'y mettent.

   Ce qui reste interdit, c'est le défilement continu : un chiffre qui bouge
   sans arrêt devient une texture. Le compteur court 420 ms puis se tait, et
   le pas en dure au moins 1 700 — la valeur passe donc les trois quarts du
   temps immobile, assez pour être lue.

   Les quatre cases partent en file, 70 ms d'écart. Quatre nombres qui
   changent exactement ensemble font un seul sursaut ; décalés, ils font une
   phrase, et l'œil les prend l'un après l'autre.

   Le nom de zone, lui, n'est pas un nombre : il ne compte pas, il se croise
   sur place. */
/* Deux cases, une seule règle : elles doivent bouger dans le cycle. Un
   nombre qui ne bouge pas n'appartient pas au dashboard, il appartient à la
   fiche signalétique — et la fiche est maintenant en pied de page.

   Les titres sont ceux d'une légende, pas d'un article : ils disent ce qui
   est montré et rien de plus. L'interprétation, si elle vient un jour, sera
   une phrase à part, pas un titre déguisé en conclusion.

   Mesuré sur les 24 pas de l'heure :
     — un seul passager, 88,9 % des courses à 6 h, 74,4 % à 22 h
     — deux passagers, 7,4 % à 6 h et 18,2 % à 22 h               (x2,5)
     — plus de deux, 3,7 % à 6 h et 8,8 % à 2 h                   (x2,4)
     — la vitesse, 10,1 mph à 17 h et 21,0 mph à 5 h              (x2,1)
     — la durée, 13,4 min à 2 h et 20,4 min à 15 h                (x1,5)
     — la carte sans pourboire, 3,8 % à 21 h et 13,9 % à 5 h      (x3,7)

   La première case porte une répartition et non un nombre, parce que ses
   parts ne culminent pas au même pas : deux passagers le soir, plus de deux
   en pleine nuit. Une part seule perdrait le décalage.

   Elle exclut de son dénominateur les courses qui ne déclarent rien :
   15,66 % des lignes, avec un taux d'absence qui suit l'heure — 9,9 % à
   16 h, 39,6 % à 4 h. Au dénominateur, la case aurait raconté son trou.

   La seconde porte la vitesse de la ville, en compteur. C'est un rapport et
   non un compte, donc un autre genre de mesure que l'anneau d'au-dessus :
   les deux cases ne se redisent pas. Et c'est le seul chiffre du dashboard
   qu'un lecteur peut vérifier contre son propre souvenir de la ville — elle
   roule à 21,0 mph à 5 h et à 10,1 mph à 17 h, et s'effondre de 11 h à 18 h
   sans se relever.

   Mesuré sur les trois cycles : x2,08 sur la journée, x2,62 sur la semaine
   — 9,06 mph un jeudi à 17 h contre 23,75 mph un dimanche à 6 h — et x1,21
   seulement sur l'année, qui est le cycle où rien ne bouge beaucoup.

   Les deux bornes de l'arc sont celles du cycle affiché, pas des bornes
   fixes : un compteur gradué de 0 à 30 aurait laissé l'aiguille dans le
   tiers du bas en permanence, et l'amplitude réelle n'aurait pas été
   lisible.

   Le sous-titre dit les deux termes du rapport, la distance et la durée,
   qui bougent tous les deux. L'arc dit « à quelle vitesse », les deux
   nombres disent « parce que ». La division est exacte, le payload portant
   mph = dist / (dur / 60).

   Écarté : l'encaissé total, corrélé aux courses à 0,995, qui les redit en
   dollars ; la zone la plus active, qui est Midtown vingt-deux pas sur
   vingt-quatre ; le nombre moyen de passagers, qui ne va que de 1,18 à
   1,39 et reste donc une case figée ; les minutes par mile, inverse exact
   de la vitesse à -0,98, qui feraient deux cases pour un seul nombre.

   Écarté aussi, et de peu : la part des courses qui touchent un aéroport,
   qui va de 3,3 % à 2 h à 21,9 % à 5 h, soit x6,63 — la plus forte
   amplitude de tout ce qui a été mesuré. Une course sur cinq à cinq heures
   du matin part de JFK ou de LaGuardia ou y va. Elle reste sur l'étagère
   parce que son dénominateur s'effondre aux heures creuses, là même où elle
   culmine : le fait est réel, mais une part qui monte quand son assiette
   descend demande une phrase, pas une case.

   La case liée au panneau allumé est partie avec ce changement. Elle
   affichait la hauteur, en chiffres, de la barre allumée dans le ruban
   d'à côté — donc le même nombre, deux fois, à trente centimètres près. Le
   bloc des nombres ne répond plus au sélecteur de mesure ; la carte, le
   ruban et les flux, eux, y répondent toujours. */
const CELLS = ["mph", "fare", "pax", "dist"];
/* Des étiquettes de légende : ce qui est mesuré, et son unité quand elle ne
   se lit pas dans le chiffre. « Nombre de passagers » ne disait pas par
   quoi on divisait, et « Vitesse de la ville » interprétait au lieu de
   nommer. */
/* L'unité est dans le titre, pas collée au nombre. Pour une valeur unique —
   un compteur, un afficheur — c'est la règle : le nombre reste nu et l'unité
   est dite une fois, à l'endroit où on va la chercher. Répéter « mph » et
   « $ » sur un chiffre qui change à chaque pas ajoute du bruit sans rien
   dire de plus. Sur un axe gradué, les deux usages se valent et le suffixe
   par graduation est courant ; ici il n'y a pas d'axe, il y a quatre
   valeurs.

   Le pour-cent fait exception et reste sur le volant : ce n'est pas une
   unité, c'est la marque d'une proportion, et deux nombres qui font un
   ensemble se lisent mal nus. */
const CELL_LABEL = { mph: "Vitesse moyenne (mph)",
                     fare: "Tarif moyen de la course ($)",
                     pax: "Passagers par course",
                     dist: "Temps et distance de la course" };

/* Un bonhomme, deux bonshommes, deux bonshommes et un plus. Le dessin dit ce
   que « 1 / 2 / 3+ » demandait de deviner, et il tient dans la hauteur d'une
   ligne de légende. */
const FIG = '<svg class="fig" viewBox="0 0 8 12" aria-hidden="true">'
  + '<circle cx="4" cy="2.9" r="2.3"/>'
  + '<path d="M0.5 12V9.5a3.5 3.5 0 0 1 7 0V12z"/></svg>';

/* Les deux répartitions. `k` est la série dans META.city, `fig` l'étiquette
   dessinée, `txt` celle que lisent les lecteurs d'écran et les légendes
   textuelles. L'ordre est celui de l'empilement et des arcs. */
const PARTS = {
  pax: [
    /* Une rampe d'ambre, du plus clair au plus foncé : « un, deux, plus de
       deux » est un ordre, et une rampe le dit là où trois teintes sans
       rapport le feraient lire comme trois catégories.

       Les trois valeurs sont fixes et non prises sur les jetons du thème.
       Le fond des bandes n'est pas le panneau de la page : c'est le creux du
       volant, le même charbon #15161a de jour comme de nuit. Une rampe qui
       suivrait le thème changerait de fond sans changer de fond.

       La rampe a été retournée, et c'est la correction qui compte. Elle
       allait du clair au foncé dans l'ordre un, deux, plus de deux — donc
       dans le sens où les arcs rétrécissent. La part de 76 % recevait le
       plus de contraste et celle de 7 % le moins : le plus petit objet du
       dessin était le plus difficile à voir. Elle va maintenant du foncé au
       clair, et le contraste contre le creux charbon suit la rareté — 5,0
       pour la part qui occupe les trois quarts de la jante, 15,5 pour celle
       qui n'en occupe qu'un quatorzième.

       C'est toujours une rampe d'une seule teinte, monotone en clarté, donc
       elle dit toujours un ordre — simplement dans l'autre sens.

       Mesuré : séparation 17,4 et 17,1 en DeltaE OKLab entre parts
       voisines, au-dessus du plancher de 15 en vision normale comme en
       deutan (16,6) et en tritan (16,0). */
    { k: ["solo"], fig: FIG, txt: "un passager",
      col: "#b07d1c", ink: "#432d05" },
    { k: ["duo"], fig: FIG + FIG, txt: "deux passagers",
      col: "#e8b44e", ink: "#7a520f" },
    { k: ["trio"], fig: FIG + FIG + '<b class="plus">+</b>',
      txt: "plus de deux", col: "#fbeccb", ink: "#a06d18" },
  ],
};

/* La valeur d'une part : la somme de ses séries. « Deux et plus » n'a pas de
   série à lui dans le payload, et n'en a pas besoin — les parts sont prises
   sur la même assiette, donc elles s'ajoutent. */
/* La couleur d'une part dans le creux du volant : la sienne si elle en a
   une, sinon un degré de la rampe grise. */
function partCol(p) { return p.col || tone(p.tone); }

/* La même part, mais posée sur le panneau de la page : le bonhomme de son
   étiquette et son repère sur la jante. Le fond n'est plus le charbon du
   creux mais le panneau, et sur un panneau blanc les deux pas clairs de la
   rampe tombaient à 1,3 et 2,1 contre 1 — le pas le plus clair était celui
   qu'on ne voyait pas. De nuit la rampe tient telle quelle ; de jour
   l'étiquette prend trois pas plus sombres de la même teinte, à 13,0, 6,9
   et 4,5 contre 1, donc toutes les trois au-dessus du plancher de 4,5, ce
   que l'ancienne encre ne faisait pas.

   Leur séparation tombe à 15,9 et 10,5 en DeltaE, sous le plancher de 15
   pour la seconde paire. C'est admis ici et seulement ici : l'étiquette
   porte un, deux ou trois bonshommes, donc l'identité de la part est dite
   par le dessin et la couleur ne fait que la confirmer. */
function partInk(p) {
  if (!p.ink) { return partCol(p); }
  return NIGHT ? partCol(p) : p.ink;
}


function partVal(part, step) {
  let v = 0;
  for (const k of part.k) { v += atStep(k, step); }
  return v;
}

/* Un degré de la rampe grise, pour une part qui ne porte pas sa couleur.
   tone = -1 sort de la rampe, d'où la brique.

   L'ambre avait été écarté quand il était la couleur de tout — la jante, les
   fenêtres des tours, la flèche. Il revient sur les parts du volant parce
   que la jante, elle, est devenue charbon : l'ambre n'y est plus la couleur
   du fond, il est la seule chose allumée dans le creux. */
function tone(t) {
  if (t < 0) { return C.brick; }
  if (t >= 1) { return C.ink; }
  return "color-mix(in oklab, " + C.ink + " "
    + Math.round(t * 100) + "%, " + C.bg + ")";
}

/* Les séries de la ville, calculées par nyc_live._city() : une part se prend
   sur la somme des courses, jamais sur la moyenne des parts de zones. */
/* Les cadrans ne suivent plus l'horloge : ils montrent la période entière,
   le pas ALL. Les bornes des arcs restent celles des vingt-quatre heures de
   la journée type, quel que soit le bouton de cycle allumé. */
const ALL = -1;
function cityS(key) { return cityOf().hour[key]; }

function atStep(key, step) {
  if (step === ALL) { return cityOf().all[key][0]; }
  const v = cityS(key), n = v.length;
  return v[((step % n) + n) % n];
}

function boot() {
  const g = document.getElementById("grid");
  for (const key of CELLS) {
    g.insertAdjacentHTML("beforeend",
      '<div class="kpi" id="c-' + key + '">'
      + '<div class="k-lab" style="color:' + C.dim + '"></div>'
      + cellBody(key) + "</div>");
  }
  /* Les quatre traits, posés après les cases : ils sont au-dessus du fond et
     sous rien, puisque les cases ne les recouvrent pas. */
  const fade = (dir) => "linear-gradient(to " + dir + ", transparent, "
    + C.rule + " 26%, " + C.rule + " 74%, transparent)";
  for (const k of ["v v1", "v v2", "h h1", "h h2"]) {
    g.insertAdjacentHTML("beforeend", '<i class="sep ' + k
      + '" style="background:' + fade(k[0] === "v" ? "bottom" : "right")
      + '"></i>');
  }
  if (PARTS.pax) { buildWheel(); }
  buildDial();
  buildSeg(document.querySelector("#c-fare .m-seg"), "DD.DD");
  buildSeg(document.querySelector("#c-fare .m-mile"), "D.DD");
  buildSeg(document.querySelector("#c-fare .m-tip"), "DD.D");
  buildNav();
  onState();
}

/* Le corps propre à chaque case, posé entre le titre et le sous-titre. Les
   deux suivent la même disposition — le dessin à gauche, les chiffres à
   droite — pour que les deux rangs se lisent comme une paire et non comme
   deux blocs empruntés ailleurs. */
function cellBody(key) {
  const night = CFG.mode === "light" ? "" : " night";
  if (key === "mph") {
    return '<div class="k-wide"><div class="k-gauge">'
      + '<svg class="k-dial" viewBox="0 0 200 96" aria-hidden="true">'
      + "</svg></div></div>";
  }
  if (key === "fare") {
    return '<div class="k-seg' + night + '"><div class="m-win">'
      + '<div class="m-top"><span class="lb">tarif $</span>'
      + '<svg class="m-seg" viewBox="0 0 ' + segBox("DD.DD")
      + '" aria-hidden="true"></svg></div>'
      /* Deux petits afficheurs sous la course.

         Le prix du mile, parce que c'est lui qui fait le tarif — à 8,21 $ le
         mile et 3,99 mi de trajet, la course vaut 32,76 $. L'étiquette est
         écrite en mots : « $/mi » demandait de deviner qu'il s'agissait d'un
         prix et non d'une distance.

         La part des courses laissant un pourboire, et c'est bien ce que
         l'étiquette dit — « avec pourb. », et non « pourboire », qui aurait
         annoncé un taux. Quatre courses sur cinq, ce qui surprend, et ce
         n'est pourtant qu'un plancher : les 11 à 19 % de courses payées en
         espèces n'enregistrent jamais de pourboire dans les données de la
         TLC, qu'il y en ait eu un ou non. */
      + '<div class="m-row">'
      + '<span class="m-one">'
      + '<svg class="m-sm m-mile" viewBox="0 0 ' + segBox("D.DD")
      + '" aria-hidden="true"></svg>'
      + '<span class="lb">le mile</span></span>'
      + '<span class="m-one">'
      + '<svg class="m-sm m-tip" viewBox="0 0 ' + segBox("DD.D")
      + '" aria-hidden="true"></svg>'
      + '<span class="lb">avec pourb. %</span></span></div>'
      + "</div></div>";
  }
  if (key === "pax") {
    return '<div class="k-wide"><div class="k-wheel">'
      + '<canvas class="k-3d" aria-hidden="true"></canvas>'
      + '<svg class="k-rim" viewBox="0 0 200 100" aria-hidden="true"></svg>'
      + "</div></div>";
  }
  /* Le temps d'abord : c'est ce qu'on lit sur un GPS, et il est en minutes
     et secondes comme une durée de trajet, pas en minutes décimales. */
  return '<div class="k-nav"><canvas class="k-map" aria-hidden="true"></canvas>'
    + navStack() + "</div>";
}

/* Le volant. La jante porte les deux parts, et c'est le seul endroit où les
   données sont : le moyeu et les trois branches sont l'objet, pas la mesure.

   Chaque arc porte sa longueur en dasharray et son départ en dashoffset, donc
   une transition CSS sur ces deux propriétés fait tourner la répartition sans
   la redessiner. L'origine est à midi — `rotate(-90)` — et les arcs tournent
   dans le sens des aiguilles.

   Un jour entre les deux parts, de trois pixels, pris sur la longueur de
   chaque arc : deux aplats qui se touchent se lisent comme un seul. */
/* Le demi-volant. Le moyeu est au bas du cadre et la jante fait un
   demi-tour, de gauche à droite en passant par le haut : les deux parts se
   lisent donc dans l'ordre de la lecture, et non à partir de midi comme sur
   un anneau. Le bas du moyeu sort du cadre, qui le coupe — c'est ce qui en
   fait un volant et non une roue. */
const WH_CX = 100, WH_CY = 96, WH_R = 48, WH_W = 15;
/* Le relief du volant et l'ombre portée changent de force selon le thème :
   un voile blanc sur une page sombre ne fait pas le même effet que sur une
   page claire. */
const NIGHT = CFG.mode === "dark";
/* Les longueurs sont dites en centièmes : `pathLength="100"` fait que le
   navigateur lit les pointillés dans cette échelle, et une part de 24,6 % se
   pose telle quelle. Sans cela il faudrait la longueur de la demi-ellipse,
   que le navigateur et nous ne calculerions pas de la même façon. */
const WH_C = 100;
const WH_GAP = 1.6;                       /* le jour entre deux parts, en % */
/* L'ellipse des étiquettes. Une ellipse parce que la case est deux fois plus
   large que haute ; ses rayons sont pris pour que l'étiquette reste hors de
   la jante et dans le cadre.

   Vérifié sur les trois cycles : « un passager » va de 67,4 % à 90,8 %, donc
   le milieu de son arc tient entre 241 et 262 degrés.

   Trois parts et non deux : « deux passagers » avait disparu dans un
   « deux et plus » qui cachait le plus mobile des trois — la part des courses
   à deux va de 7,4 % à 18,2 % sur la journée, soit deux fois et demie, quand
   celle des solitaires ne bouge que d'un cinquième.

   Mais à trois, les deux petites parts font un arc de 25 et un de 11 degrés,
   et leurs milieux sont à vingt pixels l'un de l'autre : deux étiquettes s'y
   recouvrent. Elles sont donc posées au milieu de leur arc puis écartées
   jusqu'à un pas minimal, en gardant leur ordre — c'est la pose d'étiquettes
   sous contrainte, pas un placement libre. Chacune porte un trait de la
   teinte de sa part, qui dit à quel arc elle appartient quand elle a glissé
   loin de lui. */
/* Le rayon où se posent les étiquettes part de la jante, et s'écarte de la
   demi-largeur ou de la demi-hauteur de l'étiquette selon la direction : une
   boîte posée à rayon constant chevauche la jante dès que son grand côté
   pointe vers elle. C'est la fonction d'appui du rectangle, et c'est ce qui
   garantit qu'aucun chiffre ne passe par-dessus la jante.

   Les deux bouts où elles s'arrêtent : vers l'horizontale, une étiquette
   descendrait sous le cadre de 200 x 100. */
const TAG_PAD = WH_R + WH_W / 2 + 3;
/* Le pas minimal est petit : les étiquettes doivent rester en face de leur
   part, donc l'écartement ne sert qu'à les décoller quand deux parts sont
   voisines et minces. À 0,30 l'étiquette des deux-passagers se retrouvait à
   vingt degrés de son arc ; à 0,13 elle en est à dix, et les deux boîtes ne
   se recouvrent pas — vérifié sur les trois cycles. */
const TAG_MIN = 0.12, TAG_LO = 0.09, TAG_HI = 0.91;

/* Les places des étiquettes sur le demi-tour, en fraction. Une passe vers
   l'avant pour écarter, une vers l'arrière pour rentrer dans le cadre. */
function tagSlots(vals) {
  const n = vals.length, t = [];
  let acc = 0;
  for (let i = 0; i < n; i++) {
    t.push((acc + vals[i] / 2) / 100);
    acc += vals[i];
  }
  t[0] = Math.max(TAG_LO, t[0]);
  for (let i = 1; i < n; i++) { t[i] = Math.max(t[i], t[i - 1] + TAG_MIN); }
  t[n - 1] = Math.min(TAG_HI, t[n - 1]);
  for (let i = n - 2; i >= 0; i--) { t[i] = Math.min(t[i], t[i + 1] - TAG_MIN); }
  return t;
}

/* La jante n'est plus dessinée : elle est rendue. Le SVG ne garde que les
   repères de part, qui doivent rester au-dessus du relief, et les étiquettes
   restent du HTML posé par-dessus.

   Pourquoi un rendu et non un dessin : un tube gainé se lit par ses reflets,
   et un reflet sur un tore est une chose qu'un dégradé SVG approche mais ne
   tient pas — il est juste au milieu de la bande et faux sur les bords, parce
   qu'un dégradé ne sait pas que la surface tourne. Quinze arrêts de dégradé,
   deux filets et un spéculaire flouté donnaient une jante qui se lisait comme
   un ruban peint. La même jante, posée dans une scène avec une lumière et un
   studio en réflexion, se lit comme une pièce. */

/* Les proportions sont celles du SVG, à l'échelle près : rayon 48, bande 15,
   moyeu 21, barre de 46 de demi-largeur sur 13 de haut, dans une tuile de
   200 x 100. Le facteur 1,055 compense l'inclinaison de la caméra : sans lui
   le haut du jonc tombait à 43,5 % de la hauteur au lieu des 40,5 % du SVG. */
const W3 = {
  R: 2.0 * 1.055,
  TILT: 0.30,            /* la jante est couchée vers l'arrière */
  YAW: -0.20,            /* et vue légèrement de côté : sans lacet, un tore
                            vu de face redevient un anneau dessiné */
  YC: -1.8994,           /* le centre tombe à 96 % de la hauteur, comme le SVG */
  FOV: 32, DIST: 7.2,    /* distance sur rayon = 2,95 : c'est la perspective
                            qui donne le volume, pas le nombre de polygones */
  SLOT: 0.152,           /* demi-épaisseur du creux */
  LIT: 0.138,            /* demi-épaisseur de la bande de jauge — la bande
                            élargie. À 0,100 dans un creux de 0,125, elle
                            était un filet au fond d'une gorge : de loin on
                            voyait la gorge, pas la part. Elle remplit
                            maintenant le creux à quatre-vingt-onze pour
                            cent, et c'est la couleur qu'on lit. */
};
W3.TUBE = W3.R * 7.5 / 48;
W3.HUB = W3.R * 21 / 48;
W3.ARM_W = W3.R * 46 / 48;
W3.ARM_H = W3.R * 13 / 48;

/* Un point de la section du jonc. La section est un cercle de rayon TUBE
   centré sur le cercle de rayon R : tout ce qui est à moins de TUBE de ce
   centre est dans la matière, donc invisible. phi = 90 est la face tournée
   vers l'oeil, phi = 0 la lèvre extérieure. */
function w3Tube(phiDeg, push) {
  const a = phiDeg * Math.PI / 180, d = W3.TUBE + (push || 0);
  return { r: W3.R + Math.cos(a) * d, z: Math.sin(a) * d };
}

/* three.js r128 n'a pas de gestion automatique des couleurs : un hexadécimal
   donné à un matériau est pris pour une valeur linéaire. Écrit tel quel avec
   outputEncoding sRGB, le charbon #4e5054 ressortait à #82868c. */
function w3Srgb(hex) {
  return new THREE.Color(hex).convertSRGBToLinear();
}

/* La couleur d'une part passe par un canvas. Le ramp est écrit en
   color-mix(in oklab, ...), que le navigateur rend en color(srgb ...) ou en
   oklab(...) : THREE.Color ne sait lire ni l'un ni l'autre, échoue en silence
   et reste blanc — la part de 75 % sortait blanche dans les deux thèmes. Le
   canvas, lui, sait convertir. */
const W3_SWATCH = document.createElement("canvas");
W3_SWATCH.width = W3_SWATCH.height = 1;
const W3_CTX = W3_SWATCH.getContext("2d");

function w3Css(css) {
  W3_CTX.clearRect(0, 0, 1, 1);
  W3_CTX.fillStyle = "#000000";
  W3_CTX.fillStyle = css;
  W3_CTX.fillRect(0, 0, 1, 1);
  const d = W3_CTX.getImageData(0, 0, 1, 1).data;
  return new THREE.Color(d[0] / 255, d[1] / 255, d[2] / 255)
    .convertSRGBToLinear();
}

/* Le studio en réflexion : un ciel dégradé et trois boîtes lumineuses. Le même
   dans les deux thèmes — c'est lui qui tient la jante au même gris de volant
   sur le panneau clair comme sur le panneau sombre. */
function w3EnvCanvas() {
  const w = 512, h = 256, c = document.createElement("canvas");
  c.width = w; c.height = h;
  const g = c.getContext("2d");
  const sky = g.createLinearGradient(0, 0, 0, h);
  sky.addColorStop(0, "#f4f7fb");
  sky.addColorStop(0.46, "#c9d4e2");
  sky.addColorStop(0.54, "#8e9aa9");
  sky.addColorStop(1, "#525b67");
  g.fillStyle = sky;
  g.fillRect(0, 0, w, h);
  const box = (cx, cy, rw, rh, a) => {
    const m = Math.max(rw, rh);
    const gr = g.createRadialGradient(cx, cy, 0, cx, cy, m);
    gr.addColorStop(0, "rgba(255,255,255," + a + ")");
    gr.addColorStop(1, "rgba(255,255,255,0)");
    g.save();
    g.translate(cx, cy);
    g.scale(rw / m, rh / m);
    g.translate(-cx, -cy);
    g.fillStyle = gr;
    g.fillRect(cx - rw, cy - rh, rw * 2, rh * 2);
    g.restore();
  };
  box(w * 0.26, h * 0.24, w * 0.20, h * 0.20, 1);
  box(w * 0.74, h * 0.34, w * 0.09, h * 0.22, 0.7);
  box(w * 0.52, h * 0.07, w * 0.30, h * 0.07, 0.5);
  return c;
}

/* L'objet rendu. `set` reçoit les parts en pour cent et les anime. */
const WHEEL = { ok: false, set: () => {} };

function buildWheel3D() {
  const cv = document.querySelector("#c-pax .k-3d");
  if (!cv || typeof THREE === "undefined") { return; }
  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({ canvas: cv, antialias: true,
                                         alpha: true });
  } catch (err) {
    /* Pas de WebGL : la case garde ses étiquettes et ses nombres, et c'est
       la jante seule qui manque. */
    console.warn("volant 3D indisponible", err);
    return;
  }
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.outputEncoding = THREE.sRGBEncoding;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.05;
  renderer.setClearAlpha(0);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(W3.FOV, 2, 0.1, 100);
  camera.position.set(0, 0, W3.DIST);
  camera.lookAt(0, 0, 0);

  const envTex = new THREE.CanvasTexture(w3EnvCanvas());
  envTex.mapping = THREE.EquirectangularReflectionMapping;
  /* Le canvas contient des valeurs sRGB. Sans cette ligne le PMREM les prend
     pour du linéaire et le studio éclaire quatre fois trop. */
  envTex.encoding = THREE.sRGBEncoding;
  const pmrem = new THREE.PMREMGenerator(renderer);
  pmrem.compileEquirectangularShader();
  scene.environment = pmrem.fromEquirectangular(envTex).texture;
  envTex.dispose();
  pmrem.dispose();

  const rig = new THREE.Group();
  rig.position.y = W3.YC;
  rig.rotation.x = -W3.TILT;
  rig.rotation.y = W3.YAW;
  scene.add(rig);

  /* Couleur volant, relevée sur une photo de volant de série : le jonc y
     tourne autour de #434444, neutre, avec des reflets jusqu'à #7a7c7e. C'est
     un charbon, pas un gris moyen, et il est le même dans les deux thèmes —
     il se détache du panneau clair comme du panneau sombre. Un jonc charbon
     ne se lit pas par sa matière diffuse, trop sombre pour montrer un
     dégradé : il se lit par ses reflets, d'où un vernis net et serré.

     Pas de grain de cuir : à 200 pixels de large il se moyenne en gris, et
     c'était une texture de 256 carrés par case pour rien. */
  const matLeather = new THREE.MeshPhysicalMaterial({
    color: w3Srgb(0x4e5054), roughness: 0.60, metalness: 0.0,
    clearcoat: 0.50, clearcoatRoughness: 0.28,
    /* Le studio sert les reflets, pas l'éclairage général : à pleine
       intensité il remontait le jonc de #434444 à #82868c. */
    envMapIntensity: 0.45
  });
  const matPlastic = new THREE.MeshStandardMaterial({
    color: w3Srgb(0x3c3d41), roughness: 0.52, metalness: 0.08,
    envMapIntensity: 0.5
  });
  const matPad = new THREE.MeshStandardMaterial({
    color: w3Srgb(0x2e2f33), roughness: 0.78, metalness: 0.04,
    envMapIntensity: 0.5
  });
  const matChrome = new THREE.MeshStandardMaterial({
    color: w3Srgb(0xa8adb4), roughness: 0.26, metalness: 1.0
  });

  rig.add(new THREE.Mesh(new THREE.TorusGeometry(W3.R, W3.TUBE, 24, 180),
                         matLeather));

  /* Les coutures, posées SUR la surface du jonc et non dedans, à cinquante
     degrés de part et d'autre de la face avant. */
  [50, 130].forEach(phi => {
    const p = w3Tube(phi, 0);
    const st = new THREE.Mesh(
      new THREE.TorusGeometry(p.r, 0.013, 8, 160),
      new THREE.MeshStandardMaterial({ color: w3Srgb(0x9a8c6e),
                                       roughness: 0.85 }));
    st.position.z = p.z;
    rig.add(st);
  });

  /* La barre horizontale du SVG, en volume, puis le moyeu et son cache. */
  const arm = new THREE.Mesh(
    new THREE.CylinderGeometry(W3.ARM_H * 0.5, W3.ARM_H * 0.5,
                               W3.ARM_W * 2, 18), matPlastic);
  arm.rotation.z = Math.PI / 2;
  arm.scale.set(1, 1, 0.42);
  arm.position.z = -0.03;
  rig.add(arm);

  const hub = new THREE.Mesh(
    new THREE.CylinderGeometry(W3.HUB * 0.97, W3.HUB, 0.34, 44), matPlastic);
  hub.rotation.x = Math.PI / 2;
  hub.position.z = -0.06;
  rig.add(hub);

  const hubRing = new THREE.Mesh(
    new THREE.TorusGeometry(W3.HUB * 0.97, 0.034, 12, 56), matChrome);
  hubRing.position.z = 0.10;
  rig.add(hubRing);

  const pad = new THREE.Mesh(
    new THREE.CylinderGeometry(W3.HUB * 0.70, W3.HUB * 0.84, 0.11, 44),
    matPad);
  pad.rotation.x = Math.PI / 2;
  pad.position.z = 0.15;
  rig.add(pad);

  const seam = new THREE.Mesh(
    new THREE.BoxGeometry(W3.HUB * 1.2, 0.020, 0.020),
    new THREE.MeshStandardMaterial({ color: w3Srgb(0x2b2b2e),
                                     roughness: 0.95 }));
  seam.position.z = 0.205;
  rig.add(seam);

  [0, 120, 240].forEach(deg => {
    const a = (deg - 90) * Math.PI / 180, rs = W3.HUB * 0.56;
    const screw = new THREE.Mesh(
      new THREE.CylinderGeometry(0.034, 0.034, 0.03, 10),
      new THREE.MeshStandardMaterial({ color: w3Srgb(0x3a3a3d),
                                       roughness: 0.6, metalness: 0.4 }));
    screw.rotation.x = Math.PI / 2;
    screw.position.set(Math.cos(a) * rs, Math.sin(a) * rs, 0.20);
    rig.add(screw);
  });

  const boss = new THREE.Mesh(
    new THREE.CylinderGeometry(W3.HUB * 0.38, W3.HUB * 0.38, 0.07, 28),
    matPlastic);
  boss.rotation.x = Math.PI / 2;
  boss.position.z = 0.23;
  rig.add(boss);
  const bossRing = new THREE.Mesh(
    new THREE.TorusGeometry(W3.HUB * 0.38, 0.018, 8, 36), matChrome);
  bossRing.position.z = 0.255;
  rig.add(bossRing);

  /* La gorge : un creux sombre posé sur la face avant du jonc, dans lequel
     les parts s'allument. C'est le creux qui donne le relief, la bande n'a
     qu'à porter la couleur. */
  const base = w3Tube(90, 0);
  const slot = new THREE.Mesh(
    new THREE.TorusGeometry(base.r, W3.SLOT, 10, 150, Math.PI),
    new THREE.MeshStandardMaterial({ color: w3Srgb(0x15161a), roughness: 0.92,
                                     envMapIntensity: 0.3 }));
  slot.position.z = base.z;
  rig.add(slot);

  /* La face avant du creux avance de SLOT. La bande doit donc avancer d'au
     moins SLOT - LIT pour ne pas disparaître dans le solide du creux : c'est
     exactement ce qui la rendait invisible. Elle dépasse ici de 0,010. */
  const band = w3Tube(90, W3.SLOT - W3.LIT + 0.010);

  /* Un tore par part, refait à sa longueur quand la part change.

     Il était construit une fois sur le demi-tour entier, et chaque part n'en
     montrait qu'un début par setDrawRange. C'était faux : dans un
     TorusGeometry de three.js, les index sont écrits anneau radial par
     anneau radial, et chaque anneau court sur tout l'arc. Tronquer le buffer
     ne raccourcit donc pas l'arc — il rogne la largeur de la bande. Les
     trois parts sortaient à trois largeurs différentes et se recouvraient.

     Refaire la géométrie coûte trois tores de mille sommets par image
     d'animation, soit vingt-cinq images par pas de cycle. C'est le prix d'un
     arc juste, et il est petit. */
  const RAD = 12;
  const arcs = PARTS.pax.map(p => {
    /* toneMapped à faux : la bande doit sortir exactement à la couleur du
       jeton. Le tone-mapping ACES, lui, est fait pour les surfaces éclairées.
       Et un matériau éclairé repeignait la part : la part grise de 75 %
       sortait blanche, et le ramp sur l'encre disparaissait. */
    const mat = new THREE.MeshBasicMaterial({ color: w3Css(partCol(p)),
                                              toneMapped: false });
    const mesh = new THREE.Mesh(
      new THREE.TorusGeometry(band.r, W3.LIT, RAD, 8, 0.001), mat);
    mesh.position.z = band.z;
    rig.add(mesh);
    return { mat: mat, mesh: mesh };
  });

  /* Éclairage contrasté, puisque c'est lui qui sculpte : une clé franche, un
     contre-jour qui détache la silhouette, et peu d'ambiante — une ambiante
     forte remplissait les ombres et réaplatissait la pièce. */
  const keyL = new THREE.DirectionalLight(0xffffff, 1.15);
  keyL.position.set(-4, 5, 6);
  scene.add(keyL);
  const rimL = new THREE.DirectionalLight(0xffffff, 0.8);
  rimL.position.set(5, -1, -4);
  scene.add(rimL);
  scene.add(new THREE.AmbientLight(0xffffff, 0.14));

  let W = 0, H = 0;
  function draw() {
    const w = cv.clientWidth, h = cv.clientHeight;
    if (!w || !h) { return; }
    if (w !== W || h !== H) {
      W = w; H = h;
      renderer.setSize(w, h, false);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
    }
    renderer.render(scene, camera);
  }

  /* La pose des parts. Un tore tourne dans le sens inverse des aiguilles
     depuis l'axe des x : on le place par sa fin, jamais par un miroir qui
     retournerait aussi ses normales. */
  const gapF = WH_GAP / WH_C;
  function lay(vals) {
    let acc = 0;
    arcs.forEach((a, i) => {
      const frac = Math.max(vals[i], 0) / WH_C;
      /* Le jour est pris moitié à chaque bout de l'arc, donc le milieu de la
         part ne bouge pas quand le jour change. */
      const len = Math.max(frac - gapF, 0) * Math.PI;
      /* Le pas de segment est pris sur la longueur, pas sur le demi-tour :
         une part de huit pour cent n'a pas besoin de cent quarante segments,
         et une part de soixante-quinze en a besoin de cent cinquante. */
      a.mesh.geometry.dispose();
      a.mesh.geometry = new THREE.TorusGeometry(
        band.r, W3.LIT, RAD, Math.max(6, Math.round(len * 70)),
        Math.max(len, 0.0001));
      a.mesh.visible = len > 0.0005;
      a.mesh.rotation.z = Math.PI - (acc + frac - gapF / 2) * Math.PI;
      acc += frac;
    });
    draw();
  }

  /* L'animation d'un pas : les parts glissent vers leur nouvelle valeur sur
     la durée que le composant pose dans --arc, la même que les nombres et les
     étiquettes. Sans elle, les arcs sautaient pendant que tout le reste
     glissait. */
  const cur = PARTS.pax.map(() => 0);
  let from = cur.slice(), to = cur.slice(), t0 = 0, dur = 0, raf = 0;
  const still = window.matchMedia
    && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  function tick(now) {
    const k = dur > 0 ? Math.min((now - t0) / dur, 1) : 1;
    /* La même courbe que les transitions CSS de la case. */
    const e = 1 - Math.pow(1 - k, 3);
    lay(from.map((v, i) => v + (to[i] - v) * e));
    raf = k < 1 ? requestAnimationFrame(tick) : 0;
    if (!raf) { from = to.slice(); }
  }

  WHEEL.ok = true;
  WHEEL.set = vals => {
    to = vals.slice();
    if (still) { from = to.slice(); lay(to); return; }
    const css = getComputedStyle(document.documentElement)
      .getPropertyValue("--arc").trim();
    dur = css.endsWith("ms") ? parseFloat(css)
        : css.endsWith("s") ? parseFloat(css) * 1000 : 420;
    t0 = performance.now();
    if (!raf) { raf = requestAnimationFrame(tick); }
  };

  lay(cur);
  if (window.ResizeObserver) { new ResizeObserver(draw).observe(cv); }
  else { window.addEventListener("resize", draw); }
}

function buildWheel() {
  const el = document.querySelector("#c-pax .k-rim");
  const R1 = WH_R + WH_W / 2;
  buildWheel3D();
  /* Le repère de chaque part, juste en dehors de la bande : un trait de la
     couleur de la part, posé au milieu de son arc, qui tourne quand l'arc
     change de taille. C'est lui qui lie l'étiquette à sa part.

     Sans lui, l'étiquette restait souvent immobile d'un pas à l'autre : la
     règle d'écartement la retient quand deux parts voisines sont minces, et
     une étiquette qui ne bouge pas ne dit pas qu'elle appartient à un arc
     qui, lui, a bougé. Le repère n'a personne à éviter, donc il est toujours
     exactement au milieu de sa part. */
  el.innerHTML = PARTS.pax.map((p, i) =>
    '<g class="pt pt' + i + '" transform="rotate(0 ' + WH_CX + " "
    + WH_CY + ')"><line x1="' + (WH_CX - R1 - 1.5) + '" y1="' + WH_CY
    + '" x2="' + (WH_CX - R1 - 5.5) + '" y2="' + WH_CY + '" stroke="'
    + partInk(p) + '" stroke-width="2" stroke-linecap="round"/></g>')
    .join("");
  buildTags();
}

/* La flèche de position et sa boussole. Le plan de rues l'avait remplacée un
   temps : une trame de rues autour d'une flèche redevenait un écran, et
   c'était l'écran qu'on venait d'enlever. Ici il n'y a que des traits sur un
   cercle, arrondis, et la flèche au milieu.

   Le tout est couché : un facteur sur les ordonnées suffit, et la rotation de
   la flèche se fait dans le groupe couché, donc elle tourne dans le plan du
   sol et non dans celui de l'écran. C'est la même vue que la carte de la
   ville deux blocs plus bas, et c'est la vue qu'on a d'une boussole tenue
   dans la main.

   Le cône est l'incertitude du cap, comme sur un téléphone — large à la
   pointe, éteint au bord. Il tourne avec la flèche parce qu'il est dans le
   même groupe. */
/* ------------------------------------------------------------------
   L'écran de navigation : une maquette de quartier new-yorkais.

   La trame est celle du plan de 1811, à l'échelle, une unité pour trois
   mètres : les rues sont espacées de 200 pieds (61 m, 20 unités), l'avenue
   fait 100 pieds de large (10 unités), la rue transversale 60 (6 unités), et
   la parcelle type 25 pieds de façade (2,5 unités). L'îlot new-yorkais est
   quatre fois et demie plus long que large, et c'est ce rapport-là qui fait
   lire New York plutôt qu'un damier — d'où un seul axe d'avenue dans le
   cadre, et des rues qui le coupent tous les 20.

   Tout est de la même matière : un blanc mat à deux pour cent de clarté
   près pour le sol, la chaussée, les façades et les toits. C'est l'ombre
   qui donne le volume, et rien d'autre. Une chaussée photo-réaliste sous
   des immeubles en maquette, c'étaient deux langages dans une image.

   Rien n'est animé : la géométrie est posée une fois, et seul le ruban
   d'itinéraire change de longueur d'un pas à l'autre.
   ------------------------------------------------------------------ */
const NV3 = {
  PZ: 20,                /* l'entre-deux-rues */
  AVW: 10, STW: 6,       /* largeur de l'avenue, largeur d'une transversale */
  LOT: 2.5,              /* la façade d'une parcelle */
  XMAX: 44,              /* au-delà, rien n'entre dans le cadre */
  /* La caméra est à vingt-six, dans l'axe de l'avenue. Sa pente de visée
     vaut 27,5 degrés et la moitié de son champ vertical 22 : la première
     dépasse la seconde, donc l'horizon sort du cadre et il n'y a pas de
     ciel. La tuile porte alors sa propre teinte dans les deux thèmes. */
  POS: [3, 26, 38], LOOK: [0, 0, -12], FOV: 44,
  /* Le panneau de verre couvre la moitié gauche : la maquette glisse vers
     la part restée visible. */
  DX: -4,
  RX: 2.2, RW: 3.0,      /* le ruban, sur la voie de droite de l'avenue */
  AZ: -3, ARROW: 2.6,    /* le curseur, posé dessus */
  ZA: 34, ZB: -4, ZC: -144  /* le ruban va de ZA à ZB quand la course est
                               la plus courte du cycle, à ZC quand elle est
                               la plus longue */
};
let NAV = null;

/* Le panneau de verre et ses deux lignes. Les icônes sont un ruban
   d'itinéraire et un cadran d'horloge, au trait, à la taille du texte. */
function navStack() {
  const glass = CSS.supports("backdrop-filter", "blur(1px)")
             || CSS.supports("-webkit-backdrop-filter", "blur(1px)");
  /* La maquette est blanche dans les deux thèmes. Un panneau clair posé
     dessus peut donc être très transparent sans perdre son encre sombre ;
     un panneau sombre, non — il vire au gris moyen et son encre claire s'y
     noie. D'où deux valeurs. */
  const bg = glass ? navRgba(C.panel, CFG.mode === "light" ? 0.56 : 0.76)
                   : C.panel;
  const line = navRgba(C.rule, glass ? 0.55 : 1);
  const row = (ico, span, k, top) =>
    '<div class="row" style="' + (top ? "border-top:1px solid " + line : "")
    + '"><svg viewBox="0 0 20 20" stroke="' + C.dim + '">' + ico + "</svg>"
    + '<div><div class="v" style="color:' + C.ink + '">' + span
    + '</div><div class="k" style="color:' + C.dim + '">' + k
    + "</div></div></div>";
  return '<div class="k-stack" style="background:' + bg + ";border:1px solid "
    + line + '">'
    + row('<path d="M6 17c0-4 8-4 8-8a3 3 0 0 0-6 0"/>'
          + '<circle cx="6" cy="17" r="1.6"/>',
          '<span class="n-dist"></span><i>mi</i>', "distance", false)
    + row('<circle cx="10" cy="10" r="7"/><path d="M10 6v4.3l2.8 1.7"/>',
          '<span class="n-dur"></span>', "durée", true)
    + "</div>";
}

/* Une couleur de jeton, rendue transparente. Les jetons sont des #rrggbb :
   le panneau a besoin d'un alpha, et color-mix n'est pas tenu partout dans
   une iframe. */
function navRgba(hex, a) {
  const n = parseInt(hex.replace("#", ""), 16);
  return "rgba(" + ((n >> 16) & 255) + "," + ((n >> 8) & 255) + ","
    + (n & 255) + "," + a + ")";
}

/* Le curseur : une flèche à bords arrondis. Chaque sommet est remplacé par
   une courbe, puis la forme est extrudée avec un biseau — une pointe de
   navigation est une pièce, pas un triangle découpé. */
function navBlade(scale, mat) {
  const pts = [[0, 1.45], [1.1, -1.1], [0, -0.54], [-1.1, -1.1]]
    .map(q => [q[0] * scale, q[1] * scale]);
  const r = 0.24 * scale;
  const sh = new THREE.Shape();
  const n = pts.length;
  for (let i = 0; i < n; i++) {
    const a = pts[(i + n - 1) % n], b = pts[i], c = pts[(i + 1) % n];
    const la = Math.hypot(b[0] - a[0], b[1] - a[1]);
    const lc = Math.hypot(c[0] - b[0], c[1] - b[1]);
    const ra = Math.min(r, la / 2), rc = Math.min(r, lc / 2);
    const p1 = [b[0] + (a[0] - b[0]) * ra / la, b[1] + (a[1] - b[1]) * ra / la];
    const p2 = [b[0] + (c[0] - b[0]) * rc / lc, b[1] + (c[1] - b[1]) * rc / lc];
    if (i === 0) { sh.moveTo(p1[0], p1[1]); } else { sh.lineTo(p1[0], p1[1]); }
    sh.quadraticCurveTo(b[0], b[1], p2[0], p2[1]);
  }
  sh.closePath();
  const m = new THREE.Mesh(new THREE.ExtrudeGeometry(sh, {
    depth: 0.3 * scale, bevelEnabled: true, bevelSize: 0.09 * scale,
    bevelThickness: 0.09 * scale, bevelSegments: 3, curveSegments: 16 }), mat);
  m.rotation.x = -Math.PI / 2;
  return m;
}

function buildNav() {
  const cv = document.querySelector("#c-dist .k-map");
  if (!cv || typeof THREE === "undefined") { return; }
  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({ canvas: cv, antialias: true,
                                         alpha: true });
  } catch (e) { return; }
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.outputEncoding = THREE.sRGBEncoding;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 0.96;
  renderer.setClearAlpha(0);
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;

  const scene = new THREE.Scene();
  const cam = new THREE.PerspectiveCamera(NV3.FOV, 1.8, 0.5, 400);
  cam.position.set(NV3.POS[0] + NV3.DX, NV3.POS[1], NV3.POS[2]);
  cam.lookAt(NV3.LOOK[0] + NV3.DX, NV3.LOOK[1], NV3.LOOK[2]);

  /* La maquette du GPS a ses deux thèmes, comme le reste de la tuile.
     Elle était en clair seul : sur un tableau de bord sombre, une ville
     blanche dans un écran noir est le seul objet qui ne suive pas la
     page. Même ville, mêmes matières, quatre valeurs plus basses — et les
     toits restent plus clairs que les joues, sinon le relief se perd. */
  const NAVC = NIGHT
    ? { sol: 0x1b1a21, rue: 0x2b2a35, joue: 0x393848, toit: 0x474655,
        voie: 0x8fb2e4 }
    : { sol: 0xd9d6d0, rue: 0xefedea, joue: 0xe6e3de, toit: 0xf4f2ee,
        voie: 0x6f93c4 };
  const matGround = new THREE.MeshStandardMaterial({
    color: w3Srgb(NAVC.sol), roughness: 1.0 });
  const matRoad = new THREE.MeshStandardMaterial({
    color: w3Srgb(NAVC.rue), roughness: 0.98 });
  const matSide = new THREE.MeshStandardMaterial({
    color: w3Srgb(NAVC.joue), roughness: 0.95 });
  const matRoof = new THREE.MeshStandardMaterial({
    color: w3Srgb(NAVC.toit), roughness: 0.95 });

  const ground = new THREE.Mesh(new THREE.PlaneGeometry(600, 600), matGround);
  ground.rotation.x = -Math.PI / 2;
  ground.position.y = -0.04;
  ground.receiveShadow = true;
  scene.add(ground);

  const slab = (w, d, x, z) => {
    const m = new THREE.Mesh(new THREE.BoxGeometry(w, 0.1, d), matRoad);
    m.position.set(x, 0.01, z);
    m.receiveShadow = true;
    scene.add(m);
  };
  slab(NV3.AVW, 440, 0, -60);
  for (let k = -8; k <= 2; k++) {
    slab(2 * NV3.XMAX + 30, NV3.STW, 0, k * NV3.PZ);
  }

  /* Générateur à congruence linéaire : la maquette est la même à chaque
     rendu et à chaque rechargement. Une ville qui change de forme quand on
     change de cycle dirait qu'elle porte la donnée, ce qu'elle ne fait pas.

     Chaque bande entre deux rues porte deux rangées dos à dos, et chaque
     rangée avance parcelle par parcelle depuis l'avenue : c'est ce qui donne
     le front bâti continu. Une parcelle sur sept porte une tour, et la tour
     se retire sur sa base, comme l'impose le zonage de 1916. */
  let seed = 20251109;
  const rnd = () => {
    seed = (seed * 1664525 + 1013904223) % 4294967296;
    return seed / 4294967296;
  };
  const box = (w, h, d, x, y, z) => {
    const b = new THREE.Mesh(new THREE.BoxGeometry(w, h, d),
      [matSide, matSide, matRoof, matRoof, matSide, matSide]);
    b.position.set(x, y + h / 2, z);
    b.castShadow = true;
    b.receiveShadow = true;
    scene.add(b);
  };
  const ROW = (NV3.PZ - NV3.STW) / 2;
  for (let k = -8; k < 2; k++) {
    const z0 = k * NV3.PZ + NV3.STW / 2;
    for (let i = 0; i < 2; i++) {
      const rz = z0 + ROW * (i + 0.5);
      for (let sgn = -1; sgn <= 1; sgn += 2) {
        let x = NV3.AVW / 2;
        while (x < NV3.XMAX) {
          const w = NV3.LOT * (1 + Math.floor(rnd() * 3));
          const cx = sgn * (x + w / 2);
          const d = ROW - 0.5;
          if (rnd() < 0.14) {
            const h = 9 + rnd() * 5;
            box(w - 0.2, h, d, cx, 0, rz);
            box(w * 0.62, 17 + rnd() * rnd() * 32, d * 0.62, cx, h, rz);
          } else {
            box(w - 0.2, 7 + rnd() * 9.5, d, cx, 0, rz);
          }
          x += w;
        }
      }
    }
  }

  /* L'itinéraire. Sans lui la tuile n'est pas un GPS, c'est une maquette.
     Le ruban est construit sur une longueur de 1 et mis à l'échelle par
     setNav : refaire sa géométrie à chaque pas serait une allocation pour
     un dessin qui ne change que de longueur.

     Pas de virage : vu depuis l'axe de l'avenue, une transversale n'est
     qu'un interstice entre deux fronts bâtis, et tout ce qui s'y passe est
     masqué. */
  const matRoute = new THREE.MeshStandardMaterial({
    color: w3Srgb(NAVC.voie), roughness: 0.5 });
  const ribbon = new THREE.Mesh(
    new THREE.BoxGeometry(NV3.RW, 0.09, 1), matRoute);
  ribbon.position.set(NV3.RX, 0.1, 0);
  scene.add(ribbon);
  const cap = new THREE.Mesh(
    new THREE.CylinderGeometry(NV3.RW / 2, NV3.RW / 2, 0.09, 24), matRoute);
  cap.position.set(NV3.RX, 0.1, 0);
  scene.add(cap);

  /* Le curseur. Il ne se déplace jamais — sur un GPS, c'est la carte qui
     glisse sous la flèche — mais il s'oriente : son cap porte la distance de
     la course, comme le faisait la rose des vents qu'il remplace. C'est la
     lecture nord-en-haut d'un GPS, où la carte est fixe et la flèche tourne.

     Les deux lames sont dans un groupe posé au point du curseur : une
     rotation d'Euler sur la lame elle-même serait appliquée avant son
     couchage, donc elle la ferait pivoter dans son propre plan au lieu de
     la faire tourner à plat. */
  const steer = new THREE.Group();
  steer.position.set(NV3.RX, 0, NV3.AZ);
  scene.add(steer);
  const rim = navBlade(NV3.ARROW * 1.22, new THREE.MeshStandardMaterial({
    color: w3Srgb(0xffffff), roughness: 0.5 }));
  rim.position.y = 0.22 * NV3.ARROW;
  rim.castShadow = true;
  steer.add(rim);
  const head = navBlade(NV3.ARROW, new THREE.MeshStandardMaterial({
    color: w3Srgb(0xe2452c), roughness: 0.4 }));
  head.position.y = 0.46 * NV3.ARROW;
  steer.add(head);

  /* Lumière de maquette : un ciel large et doux, une clé qui pose les
     ombres. Sur du blanc, une clé trop forte brûle les toits et la ville
     perd son relief ; sur du sombre, c'est l'inverse — l'ombre portée ne
     se voit plus sur un sol déjà noir, et c'est la clé qui doit détacher
     les façades. Elle est donc chaude et un peu plus franche la nuit. */
  const key = new THREE.DirectionalLight(
    NIGHT ? 0xffeccb : 0xffffff, NIGHT ? 1.4 : 1.25);
  key.position.set(-70, 110, 60);
  key.castShadow = true;
  key.shadow.mapSize.set(1024, 1024);
  key.shadow.camera.left = -70;
  key.shadow.camera.right = 70;
  key.shadow.camera.top = 100;
  key.shadow.camera.bottom = -100;
  key.shadow.camera.near = 10;
  key.shadow.camera.far = 300;
  key.shadow.bias = -0.0016;
  scene.add(key);
  scene.add(NIGHT
    ? new THREE.HemisphereLight(0x5d5a78, 0x13121a, 0.62)
    : new THREE.HemisphereLight(0xffffff, 0x9a968e, 0.82));

  let W = 0, H = 0;
  const draw = () => {
    const w = cv.clientWidth, h = cv.clientHeight;
    if (!w || !h) { return; }
    if (w !== W || h !== H) {
      W = w; H = h;
      renderer.setSize(w, h, false);
      cam.aspect = w / h;
      cam.updateProjectionMatrix();
    }
    renderer.render(scene, cam);
  };
  NAV = { draw: draw, ribbon: ribbon, cap: cap, steer: steer };
  draw();
  if (window.ResizeObserver) { new ResizeObserver(draw).observe(cv); }
}

/* Ce que la maquette dit, et elle ne dit que ça : la distance de la course.
   Elle le dit deux fois — par le cap du curseur et par la longueur du ruban
   qui court devant lui. Deux fois la même mesure, donc aucune ne contredit
   l'autre ; le cap se lit d'un coup d'oeil, la longueur se lit en regardant
   où la route s'arrête. Le reste de la ville est du décor et ne prétend
   rien mesurer.

   La course du cap est de 70 degrés, 35 de part et d'autre de l'axe de
   l'avenue. Au-delà, la flèche pointe dans une façade. */
function setNav(cell, step, delay) {
  rollCell(cell.querySelector(".n-dur"), "dist/min",
           atStep("dur", step), mmss, delay);
  rollCell(cell.querySelector(".n-dist"), "dist/mi",
           atStep("dist", step), x => un(x, 2), delay);
  if (!NAV) { return; }
  const f = diFrac(atStep("dist", step), cycleRange("dist"));
  const zEnd = NV3.ZB + (NV3.ZC - NV3.ZB) * f;
  const len = NV3.ZA - zEnd;
  NAV.ribbon.scale.z = len;
  NAV.ribbon.position.z = (NV3.ZA + zEnd) / 2;
  NAV.cap.position.z = zEnd;
  /* Positif vers la gauche : une rotation autour de l'axe vertical emmène
     la pointe, qui regarde vers les z négatifs, vers les x négatifs. La
     course courte part à gauche, la longue à droite, comme le faisait le
     cap de la rose. */
  NAV.steer.rotation.y = (0.5 - f) * 70 * Math.PI / 180;
  NAV.draw();
}

/* Les deux étiquettes, posées par-dessus le volant. Elles sont dans le bloc
   et non dans le SVG : leur place suit la part, et une transition de
   `transform` sur un élément HTML est tenue partout. */
function buildTags() {
  const el = document.querySelector("#c-pax .k-wheel");
  el.insertAdjacentHTML("beforeend", PARTS.pax.map((p, i) =>
    '<div class="tag" id="tg-pax-' + i + '" style="color:' + C.ink + '">'
    /* Le dessin porte la couleur de sa part : c'est ce qui dit de quel arc
       l'étiquette parle, maintenant que le trait de teinte est parti. Le
       chiffre, lui, reste à l'encre du texte. */
    + '<span class="kt" style="color:' + partInk(p) + '">' + p.fig + "</span>"
    + '<b class="kv" id="kv-pax-' + i + '"></b></div>').join(""));
}

/* Le cadran. Course de DI_SWEEP degrés à partir de DI_A0, mesuré depuis
   l'est et dans le sens des aiguilles — l'axe des ordonnées de SVG
   descendant, c'est bien le sens horaire à l'écran. À f = 0 l'aiguille
   pointe en bas à gauche, à f = 0,5 vers le haut, à f = 1 en bas à droite :
   la course d'un compteur de voiture.

   L'aiguille est dessinée une fois dans la direction de f = 0, puis
   tournée. Un sinus par trame donnerait le même résultat pour plus de
   calcul, et surtout sans transition CSS. */
const DI_CX = 100, DI_CY = 56, DI_R = 40, DI_A0 = 150, DI_SWEEP = 240;

function diPt(f, r) {
  const a = (DI_A0 + f * DI_SWEEP) * Math.PI / 180;
  return [DI_CX + r * Math.cos(a), DI_CY + r * Math.sin(a)];
}

/* Un trait de graduation. L'épaisseur et l'opacité sont données : la
   graduation a trois rangs, et c'est leur inégalité qui la fait lire. */
function diTick(f, r1, r2, w, col, op) {
  const a = diPt(f, r1), b = diPt(f, r2);
  return '<line x1="' + a[0].toFixed(2) + '" y1="' + a[1].toFixed(2)
    + '" x2="' + b[0].toFixed(2) + '" y2="' + b[1].toFixed(2) + '" stroke="'
    + col + '" stroke-width="' + w + '" stroke-linecap="round" opacity="'
    + op + '"/>';
}

/* Une graduation principale : un coin, large au pied et étroit à la pointe,
   et non un trait épais à bouts ronds. C'est la taille des graduations d'un
   cadran de sport — la pièce est emboutie, donc elle a une arête. */
function diWedge(f, r1, r2, w1, w2, col) {
  const a = (DI_A0 + f * DI_SWEEP) * Math.PI / 180;
  const cs = Math.cos(a), sn = Math.sin(a);
  const px = -sn, py = cs;
  const pt = (r, w) => (DI_CX + cs * r + px * w).toFixed(2) + ","
    + (DI_CY + sn * r + py * w).toFixed(2);
  return '<polygon class="maj" points="' + pt(r1, w2) + " " + pt(r2, w1)
    + " " + pt(r2, -w1) + " " + pt(r1, -w2) + '" fill="' + col + '"/>';
}

/* ------------------------------------------------------------------
   L'écran à cristaux liquides du cadran.

   Les couleurs ne sont pas choisies, elles sont relevées sur la photo d'un
   afficheur réel, pixel par pixel : le verre va de #86a94e en haut à gauche
   à #637f3f en bas à droite, et l'encre des segments est #1f3413, un olive
   très sombre et jamais un noir.

   Ce qui fait lire un écran plutôt qu'un rectangle vert, dans l'ordre : les
   segments éteints, dessinés sous les chiffres ; le creux, une paroi sombre
   et l'ombre que son bord haut porte sur le verre ; et les chiffres à sept
   segments, penchés de sept degrés comme sur un afficheur de série.
   ------------------------------------------------------------------ */

/* Un barreau horizontal et un barreau vertical, tous deux en hexagone :
   c'est la forme d'un segment réel, pointu aux deux bouts pour que deux
   segments voisins se rejoignent sans se chevaucher. */
function diHbar(x, y, L, t) {
  const h = t / 2;
  return [[x, y], [x + h, y - h], [x + L - h, y - h], [x + L, y],
          [x + L - h, y + h], [x + h, y + h]];
}
function diVbar(x, y, L, t) {
  const h = t / 2;
  return [[x, y], [x + h, y + h], [x + h, y + L - h], [x, y + L],
          [x - h, y + L - h], [x - h, y + h]];
}
function diPoly(pts, attr) {
  return '<polygon points="' + pts.map(q => q[0].toFixed(2) + ","
    + q[1].toFixed(2)).join(" ") + '" ' + attr + "/>";
}

const DI_SEG7 = { "0": "abcdef", "1": "bc", "2": "abged", "3": "abgcd",
                  "4": "fgbc", "5": "afgcd", "6": "afgedc", "7": "abc",
                  "8": "abcdefg", "9": "abcdfg" };

/* Un chiffre. x et y sont le coin haut gauche de la cellule, w et h sa
   taille, t l'épaisseur du segment, g le jour laissé aux angles. Les
   segments éteints sont toujours dessinés : c'est eux qu'on voit sur un
   vrai écran, et c'est à eux qu'on le reconnaît. */
function diDigit(ch, x, y, w, h, t, g) {
  const on = DI_SEG7[ch] || "";
  const half = h / 2;
  const bars = {
    a: diHbar(x + g, y, w - 2 * g, t),
    g: diHbar(x + g, y + half, w - 2 * g, t),
    d: diHbar(x + g, y + h, w - 2 * g, t),
    f: diVbar(x, y + g, half - 2 * g, t),
    b: diVbar(x + w, y + g, half - 2 * g, t),
    e: diVbar(x, y + half + g, half - 2 * g, t),
    c: diVbar(x + w, y + half + g, half - 2 * g, t)
  };
  let out = "";
  for (const k of Object.keys(bars)) {
    out += diPoly(bars[k],
      'class="' + (on.indexOf(k) < 0 ? "seg-off" : "seg-on") + '"');
  }
  return out;
}

/* L'écran entier. w et h sont ceux du verre ; le creux et la paroi sont
   dessinés autour. Le cadre ne dépasse jamais le dernier nombre du cadran :
   à 34 de large centré sur l'axe, son bord droit tombe à 117, et le nombre
   de droite commence à 118. */
function diLcd(w, h, y, val, ann) {
  const x = DI_CX - w / 2;
  const rect = (dx, dy, rx, extra) =>
    '<rect x="' + (x - dx).toFixed(2) + '" y="' + (y - dy).toFixed(2)
    + '" width="' + (w + dx * 2).toFixed(2) + '" height="'
    + (h + dy * 2).toFixed(2) + '" rx="' + rx + '" ' + extra + "/>";
  /* Les chiffres sont calés à droite. Une cellule fait cw de large, la
     virgule un bloc carré, et l'ensemble est penché de sept degrés. */
  const cw = 4.4, ch = 8.2, ct = 1.05, gp = 0.32, sp = 1.9, cm = 2.2;
  const chars = String(val).split("");
  let wide = 0;
  for (const c of chars) { wide += (c === "," ? cm : cw + sp); }
  let cx0 = x + w - 3.0 - wide;
  /* Les chiffres occupent le bas de la vitre : la rangée du haut est
     réservée à l'annonciateur, comme sur une calculatrice scientifique où
     le DEG et le RAD sont au-dessus du nombre et jamais à côté. */
  const cy0 = y + h - 1.8 - ch;
  let digits = "";
  for (const c of chars) {
    if (c === ",") {
      digits += diPoly([[cx0, cy0 + ch], [cx0 + ct, cy0 + ch],
                        [cx0 + ct, cy0 + ch + ct], [cx0, cy0 + ch + ct]],
                       'class="seg-on"');
      cx0 += cm;
    } else {
      digits += diDigit(c, cx0, cy0, cw, ch, ct, gp);
      cx0 += cw + sp;
    }
  }
  return rect(1.5, 1.5, 3, 'fill="#0c0e0f"')
    + rect(0.7, 0.7, 2.2, 'fill="#2b2f32"')
    + rect(0, 0, 1.6, 'fill="url(#di-glass)"')
    /* L'ombre que le bord haut du creux porte sur le verre. C'est elle qui
       donne le millimètre de profondeur : sans elle, le verre est collé au
       cadran. */
    + rect(0, 0, 1.6, 'fill="url(#di-drop)"')
    + '<text x="' + (x + 3).toFixed(1) + '" y="' + (y + 4.1).toFixed(1)
    + '" class="lcd-ann">' + ann + "</text>"
    + '<g transform="translate(' + (x + w / 2).toFixed(2) + " "
    + (y + h / 2).toFixed(2) + ') skewX(-7) translate('
    + (-(x + w / 2)).toFixed(2) + " " + (-(y + h / 2)).toFixed(2) + ')">'
    + digits + "</g>"
    + rect(0, 0, 1.6, 'fill="url(#di-sheen)"')
    + rect(0, 0, 1.6, 'fill="none" stroke="#f2f6ea" stroke-opacity="0.28"'
           + ' stroke-width="0.5"');
}

/* Les dégradés du cadran. Les identifiants sont préfixés : les quatre cases
   partagent un seul document, et deux defs de même nom s'y écrasent. */
function diDefs() {
  return "<defs>"
    + '<linearGradient id="di-ndlU" x1="0" y1="0" x2="0" y2="1">'
    + '<stop offset="0" stop-color="#ff9f8a"/>'
    + '<stop offset="1" stop-color="#e2452c"/></linearGradient>'
    + '<linearGradient id="di-ndlL" x1="0" y1="0" x2="0" y2="1">'
    + '<stop offset="0" stop-color="#c22d19"/>'
    + '<stop offset="1" stop-color="#7d170a"/></linearGradient>'
    + '<radialGradient id="di-hub" cx="0.33" cy="0.28" r="0.9">'
    + '<stop offset="0" stop-color="#ffffff"/>'
    + '<stop offset="0.42" stop-color="#bcc2ca"/>'
    + '<stop offset="1" stop-color="#5a6068"/></radialGradient>'
    + '<linearGradient id="di-glass" x1="0.1" y1="0" x2="0.9" y2="1">'
    + '<stop offset="0" stop-color="#86a94e"/>'
    + '<stop offset="0.42" stop-color="#749143"/>'
    + '<stop offset="1" stop-color="#637f3f"/></linearGradient>'
    + '<linearGradient id="di-drop" x1="0" y1="0" x2="0" y2="1">'
    + '<stop offset="0" stop-color="#000000" stop-opacity="0.42"/>'
    + '<stop offset="0.3" stop-color="#000000" stop-opacity="0.06"/>'
    + '<stop offset="0.86" stop-color="#000000" stop-opacity="0"/>'
    + '<stop offset="1" stop-color="#ffffff" stop-opacity="0.18"/>'
    + "</linearGradient>"
    + '<linearGradient id="di-sheen" x1="0" y1="0" x2="0.75" y2="1">'
    + '<stop offset="0" stop-color="#ffffff" stop-opacity="0.22"/>'
    + '<stop offset="0.36" stop-color="#ffffff" stop-opacity="0.05"/>'
    + '<stop offset="0.37" stop-color="#ffffff" stop-opacity="0"/>'
    + "</linearGradient>"
    + '<filter id="di-sh" x="-70%" y="-70%" width="240%" height="240%">'
    + '<feDropShadow dx="0.9" dy="1.6" stdDeviation="1"'
    + ' flood-color="#000000" flood-opacity="0.4"/></filter>'
    + "</defs>";
}

/* L'aiguille en volume. Elle est dessinée le long de +x puis tournée de
   DI_A0 : son axe de largeur est alors l'axe des y, et un dégradé vertical
   en coordonnées de boîte lui donne un flanc clair et un flanc sombre.
   Dessinée en diagonale, le même dégradé l'aurait coupée en biais.

   Deux moitiés et non un polygone : c'est l'arête entre les deux qui fait
   le volume. Le contrepoids derrière l'axe la fait lire comme une pièce
   montée sur un pivot, et non comme un rayon. */
function diNeedle(len, hw, tail) {
  const q = (x, y) => x.toFixed(2) + "," + y.toFixed(2);
  const up = [q(len, 0), q(7, -hw), q(-tail, -hw * 0.62), q(-tail, 0),
              q(7, 0)].join(" ");
  const lo = [q(len, 0), q(7, 0), q(-tail, 0), q(-tail, hw * 0.62),
              q(7, hw)].join(" ");
  return '<g transform="translate(' + DI_CX + " " + DI_CY + ") rotate("
    + DI_A0 + ')" filter="url(#di-sh)">'
    + '<polygon points="' + up + '" fill="url(#di-ndlU)"/>'
    + '<polygon points="' + lo + '" fill="url(#di-ndlL)"/></g>';
}

/* Le chapeau d'axe : un dôme chromé, son ombre portée, et la pastille
   rouge de l'aiguille au centre. */
function diHub(r, cap) {
  return '<circle cx="' + DI_CX + '" cy="' + DI_CY + '" r="' + r
    + '" fill="url(#di-hub)" filter="url(#di-sh)"/>'
    + '<circle cx="' + DI_CX + '" cy="' + DI_CY + '" r="' + r
    + '" fill="none" stroke="#000000" stroke-opacity="0.38"'
    + ' stroke-width="0.7"/>'
    + '<circle cx="' + DI_CX + '" cy="' + DI_CY + '" r="'
    + (r * 0.34).toFixed(2) + '" fill="' + cap + '"/>';
}

/* Le cadran est nu : ni disque, ni verre, ni cercle de couronne. Un cercle
   autour de la graduation refermait le dessin sur lui-même ; sans lui, la
   graduation est le cadran. Restent le liseré rouge, la graduation, les
   nombres, l'aiguille, le moyeu et l'écran. */
function buildDial() {
  const el = document.querySelector("#c-mph .k-dial");
  el.innerHTML = diDefs()
    /* Le liseré rouge, sur le dernier cinquième de la course : la zone rouge
       d'un compteur de sport, une bande franche au bord du cadran et non une
       teinture de la course. Il a ici un sens — au-delà, la ville roule plus
       vite qu'à aucun pas du cycle. */
    + '<path d="' + diArcSeg(0.8, 1, 42.3) + '" fill="none" stroke="'
    + C.brick + '" stroke-width="2.2" stroke-linecap="round"/>'
    /* Graduation et nombres sont posés par setDial : ils tombent sur les
       nombres ronds, donc ils dépendent de la borne du cycle. */
    + '<g class="grad"></g>'
    + '<g class="ndl">' + diNeedle(33.5, 2.1, 10) + "</g>"
    + diHub(4.6, "#b02f1b")
    + '<g class="lcd"></g>';
}

/* Un morceau d'arc de la course, entre deux fractions. */
function diArcSeg(f0, f1, r) {
  const a = diPt(f0, r), b = diPt(f1, r);
  const big = (f1 - f0) * DI_SWEEP > 180 ? 1 : 0;
  return "M " + a[0].toFixed(2) + " " + a[1].toFixed(2)
    + " A " + r + " " + r + " 0 " + big + " 1 "
    + b[0].toFixed(2) + " " + b[1].toFixed(2);
}

/* La graduation. Un trait tous les demi-miles, un trait moyen au mile, un
   coin large tous les cinq. Trois rangs et non deux : à deux rangs la
   couronne est une alternance, à trois elle a une respiration, et c'est à
   ça qu'on reconnaît la graduation d'un compteur.

   Le coin est large au bord et fin vers le centre — une graduation est
   emboutie, donc elle a une arête, et non un trait épais à bouts ronds.

   C'est pour cela que la borne haute est arrondie au multiple de cinq
   au-dessus du maximum du cycle — 21,0 mph donne un cadran de 0 à 25. Un
   compteur dont l'aiguille butait pile sur la dernière graduation n'existe
   pas, et les nombres ronds ne tomberaient nulle part.

   Le demi-mile n'est tracé que jusqu'à 30 : au-delà, cinquante traits de
   plus ne sont plus une graduation mais un grisé. */
function diGrad(hi) {
  const step = hi <= 30 ? 0.5 : 1;
  const r = (x) => Math.abs(x - Math.round(x)) < 1e-6;
  let out = "";
  for (let v = 0; v <= hi + 1e-6; v += step) {
    const f = v / hi;
    if (r(v / 5)) { out += diWedge(f, 41, 35, 0.5, 0.85, C.ink); }
    else if (r(v)) { out += diTick(f, 41, 37.4, 0.8, C.dim, 1); }
    else { out += diTick(f, 41, 39.2, 0.55, C.dim, 0.5); }
  }
  /* Les nombres tiennent leur propre couronne, à 28 du centre. Posés au
     pied des graduations ils se gênaient : il fallait les faire gros pour
     qu'ils se détachent, et gros ils mangeaient la graduation. */
  for (let v = 0; v <= hi + 1e-6; v += 5) {
    const q = diPt(v / hi, 28);
    out += '<text class="bound" x="' + q[0].toFixed(1) + '" y="'
      + (q[1] + 3.5).toFixed(1) + '" text-anchor="middle" fill="' + C.ink
      + '">' + v + "</text>";
  }
  return out;
}

/* Les bornes de l'arc et la moyenne du cycle affiché. Mises en cache par
   cycle, la série ne changeant qu'avec lui.

   La course part de zéro et monte au maximum du cycle. Elle allait du
   minimum au maximum, ce qui dilatait l'amplitude mais mentait sur l'objet :
   un compteur de voiture commence à zéro, et une aiguille à mi-course doit
   dire la moitié de la vitesse maximale, pas un rang dans une plage. Le
   maximum, lui, reste celui du cycle affiché : un cadran gradué jusqu'à 30
   aurait laissé l'aiguille dans le tiers bas en permanence sur l'année, qui
   ne va que de 10,6 à 12,8 mph.

   Le repère de la moyenne reste, et c'est lui qui porte maintenant la
   comparaison : l'aiguille dit la vitesse, le repère dit où elle tombe. */
const RANGE = {};
function cycleRange(key) {
  const ck = key;
  if (!RANGE[ck]) {
    const v = cellSeries(key);
    let sum = 0;
    for (const x of v) { sum += x; }
    RANGE[ck] = { lo: 0, hi: Math.max.apply(null, v),
                  avg: v.length ? sum / v.length : 0 };
  }
  return RANGE[ck];
}

/* Le tarif d'une course. Il n'a pas de série à lui dans le payload, et n'en
   a pas besoin : le dollar par mile fois le mile par course donne le dollar
   par course. Les deux séries sont déjà servies, et le produit retombe au
   centime sur la mesure faite en SQL — 24,33 $ à 2 h, 34,76 $ à 5 h.

   C'est un rapport de deux quantités du même pas, donc la normalisation par
   heure s'y annule : le tarif moyen est vrai sur les trois cycles. */
function fareAt(step) {
  return atStep("mile", step) * atStep("dist", step);
}

/* Où tombe une valeur sur la course du cadran, bornée à [0, 1]. */
function diFrac(v, r) {
  return r.hi > r.lo ? Math.max(0, Math.min(1, (v - r.lo) / (r.hi - r.lo))) : 0;
}

/* Pose l'aiguille, le remplissage, le repère de moyenne, les deux bornes,
   la vitesse en chiffres et le compteur kilométrique.

   Les trois nombres de la case se vérifient l'un par l'autre : le cadran
   porte la vitesse, la fenêtre porte la distance, le sous-titre porte la
   durée, et la vitesse est le quotient des deux autres. Le payload le
   garantit — mph = dist / (dur / 60) — donc la case ne peut pas se
   contredire. */
const DI_SHOWN = {};
function setDial(cell, step) {
  const el = cell.querySelector(".k-dial");
  const r0 = cycleRange("mph");
  /* La borne du cadran est le multiple de cinq au-dessus du maximum du
     cycle : c'est ce qui fait tomber les graduations sur des nombres ronds. */
  const hi = Math.max(5, Math.ceil(r0.hi / 5) * 5);
  if (DI_SHOWN.hi !== hi) {
    DI_SHOWN.hi = hi;
    el.querySelector(".grad").innerHTML = diGrad(hi);
  }
  const v = cellValue("mph", step);
  const f = diFrac(v, { lo: 0, hi: hi });
  el.querySelector(".ndl").setAttribute("transform",
    "rotate(" + (f * DI_SWEEP).toFixed(2) + " " + DI_CX + " " + DI_CY + ")");
  /* L'écran ne roule pas ses chiffres : un afficheur à cristaux liquides
     saute d'une valeur à l'autre, il ne les fait pas défiler. L'aiguille,
     elle, glisse — et c'est le partage des rôles d'un vrai compteur, où le
     mouvement est mécanique et le chiffre électronique. */
  el.querySelector(".lcd").innerHTML =
    diLcd(34, 15, DI_CY + 14, un(v, 1), "MPH");
}

/* ------------------------------------------------------------------
   Les chiffres à sept segments du taximètre.

   Un afficheur à diodes se reconnaît à ses segments éteints : sur un
   radio-réveil on voit le huit derrière le un. Une police à pas fixe mise en
   rouge n'en dit rien, et il n'existe pas ici de police à sept segments sous
   licence libre. Les segments sont donc dessinés, les sept par chiffre, et le
   compteur n'allume que ceux de sa valeur.

       a            Chaque segment est un hexagone aux bouts biseautés : c'est
     f   b          la forme d'un segment réel, et c'est ce qui laisse les
       g            petites encoches aux angles.
     e   c
       d
   ------------------------------------------------------------------ */
/* Les segments étaient maigres et écartés : quatre pixels d'épaisseur dans
   une boîte de 20 sur 36, et les montants posés en dehors de la portée des
   barres. Un chiffre à sept segments ne se lit que si ses barres se touchent
   presque aux angles et si leur épaisseur fait environ le sixième de la
   hauteur — sinon ce sont sept traits, et pas un chiffre.

   La boîte fait maintenant 18 sur 32, les barres 4,4 d'épaisseur, et les
   montants partent exactement du bout des barres, donc les angles se
   rejoignent à l'encoche près. À 5,2 les barres étaient grasses et les
   contre-formes du huit se fermaient. */
const SEG_T = 2.2;               /* demi-épaisseur d'un segment */
const SEG_MAP = { "0": "abcdef", "1": "bc", "2": "abdeg", "3": "abcdg",
                  "4": "bcfg", "5": "acdfg", "6": "acdefg", "7": "abc",
                  "8": "abcdefg", "9": "abcdfg" };
/* La boîte d'un chiffre fait 18 sur 32. Les trois barres horizontales sont à
   2,8, 16 et 29,2, les quatre montants à 2,8 et 15,2. */
const SEG_GEO = {
  a: ["h", 2.8, 2.8, 15.2], g: ["h", 2.8, 16, 15.2],
  d: ["h", 2.8, 29.2, 15.2],
  f: ["v", 2.8, 2.8, 16], b: ["v", 15.2, 2.8, 16],
  e: ["v", 2.8, 16, 29.2], c: ["v", 15.2, 16, 29.2],
};

function segPoly(g) {
  const t = SEG_T;
  let pts;
  if (g[0] === "h") {
    const x0 = g[1], y = g[2], x1 = g[3];
    pts = [[x0, y], [x0 + t, y - t], [x1 - t, y - t], [x1, y],
           [x1 - t, y + t], [x0 + t, y + t]];
  } else {
    const x = g[1], y0 = g[2], y1 = g[3];
    pts = [[x, y0], [x + t, y0 + t], [x + t, y1 - t], [x, y1],
           [x - t, y1 - t], [x - t, y0 + t]];
  }
  return pts.map(q => q[0] + "," + q[1]).join(" ");
}

/* La mise en page d'un afficheur se donne par un gabarit — « DD.DD », « D.DD »
   — et non par une liste d'abscisses. Les trois afficheurs de la case ont des
   gabarits différents, et une liste par afficheur aurait été trois fois la
   même arithmétique écrite à la main.

   Un chiffre occupe 19 de large, le point 7, et il reste 5 de marge pour le
   cisaillement. Les bornes des trois séries tiennent dans ces gabarits sur
   les trois cycles : la course de 22,93 à 36,70 $, le mile de 5,83 à 9,37 $.

   La part des courses avec pourboire va de 67,5 à 84,8 % et tient donc dans
   « DD.D ». Ce que la série compte exactement : les courses payées par carte
   avec un pourboire enregistré, rapportées à toutes les courses payées —
   carte et espèces. C'est un plancher, puisque les espèces n'enregistrent
   jamais rien, et l'étiquette dit « avec pourb. » et non « pourboire » pour
   ne pas annoncer un taux. */
const SEG_W = 19, SEG_PT = 7, SEG_PAD = 3;

function segLayout(mask) {
  const cells = [], pts = [];
  let x = 0;
  for (const ch of mask) {
    if (ch === ".") { pts.push(x); x += SEG_PT; }
    else { cells.push(x); x += SEG_W; }
  }
  return { cells: cells, pts: pts, w: x + SEG_PAD + 2 };
}

function segBox(mask) { return segLayout(mask).w + " 32"; }

function buildSeg(el, mask) {
  /* Les chiffres sont penchés. C'est la marque d'un afficheur à diodes — les
     réveils, les autoradios, les taximètres le sont tous — et six degrés
     suffisent à le dire. Le cisaillement est pris autour du milieu de la
     hauteur, sinon le bas du nombre glisserait seul. */
  const L = segLayout(mask);
  let html = '<g transform="translate(' + SEG_PAD
    + ' 16) skewX(-6) translate(0 -16)">';
  for (const ox of L.cells) {
    html += '<g class="dig" transform="translate(' + ox + ' 0)">';
    for (const k of "abcdefg") {
      html += '<polygon class="off" data-seg="' + k + '" points="'
        + segPoly(SEG_GEO[k]) + '"/>';
    }
    html += "</g>";
  }
  /* Le point décimal : un carré sur la ligne de base. Un taximètre affiche
     un point et non une virgule, quelle que soit la langue du tableau de
     bord — c'est un appareil, pas une page. */
  for (const ox of L.pts) {
    html += '<g class="dig pt"><polygon class="lit" data-seg="." points="'
      + (ox + 1.1) + ",27 " + (ox + 5.9) + ",27 " + (ox + 5.9) + ",31.8 "
      + (ox + 1.1) + ',31.8"/></g>';
  }
  el.innerHTML = html + "</g>";
}

/* Allume les segments de la valeur. Les séparateurs du texte sont sautés :
   ce qui reste est la suite des chiffres, dans l'ordre des cases. Un chiffre
   absent est une espace, et n'allume rien — comme sur un vrai afficheur, où
   le zéro de tête ne s'affiche pas. */
function paintSeg(el, txt) {
  const chars = [];
  for (const ch of txt) { if (ch !== "." && ch !== ",") { chars.push(ch); } }
  const gs = el.querySelectorAll("g.dig:not(.pt)");
  for (let i = 0; i < gs.length; i++) {
    const on = SEG_MAP[chars[i]] || "";
    const ps = gs[i].querySelectorAll("polygon");
    for (let j = 0; j < ps.length; j++) {
      ps[j].setAttribute("class",
        on.indexOf(ps[j].getAttribute("data-seg")) >= 0 ? "lit" : "off");
    }
  }
}

/* Le nombre, calé à droite sur la longueur de son gabarit : le point reste
   à sa place quand le tarif passe sous dix dollars. L'afficheur étant un
   appareil, le séparateur est un point et non la virgule du texte français. */
function segFmt(x, dec, len) {
  const t = un(x, dec).replace(",", ".");
  return t.length < len ? " ".repeat(len - t.length) + t : t;
}

/* Le taximètre. Ses couleurs sont dans la feuille de style et non posées
   ici — l'afficheur est un objet, pas une case du thème. */
function setMeter(cell, step, delay) {
  rollCell(cell.querySelector(".m-seg"), "fare", fareAt(step),
           v => segFmt(v, 2, 5), delay, paintSeg);
  rollCell(cell.querySelector(".m-mile"), "mile", atStep("mile", step),
           v => segFmt(v, 2, 4), delay + 60, paintSeg);
  rollCell(cell.querySelector(".m-tip"), "tip", atStep("tip", step),
           v => segFmt(v, 1, 4), delay + 120, paintSeg);
}

/* La distance de la course, son temps, et le cap de la flèche. */
/* Une durée en minutes décimales, dite en minutes et secondes. */
function mmss(v) {
  const t = Math.max(0, Math.round(v * 60));
  const m = Math.floor(t / 60), q = t % 60;
  return (m < 10 ? "0" : "") + m + ":" + (q < 10 ? "0" : "") + q;
}

/* Pose les parts : les arcs de la jante, la place des étiquettes, les
   pourcentages. */
function setParts(key, step, delay) {
  const vals = PARTS[key].map(p => partVal(p, step));
  const slots = tagSlots(vals);
  if (key === "pax") {
    const el = document.querySelector("#c-pax .k-rim");
    const wheel = document.querySelector("#c-pax .k-wheel");
    /* Le jour est pris moitié à chaque bout de l'arc, donc le milieu de
       l'arc ne bouge pas et l'étiquette reste centrée sur sa part. */
    WHEEL.set(vals);
    let acc = 0;
    PARTS.pax.forEach((p, i) => {
      /* La place de l'étiquette, écartée de ses voisines, et son rayon pris
         sur sa propre taille : le coin d'une boîte large passerait sur la
         jante à rayon constant. Les tailles de secours servent hors
         navigateur, où rien n'est mesuré. */
      /* Le repère va au milieu exact de la part, mesuré sur les valeurs et
         non sur les places écartées : c'est la donnée, il n'a rien à
         éviter. */
      const pt = el.querySelector(".pt" + i);
      const half = (acc + vals[i] / 2) / WH_C * 180;
      pt.setAttribute("transform",
        "rotate(" + half.toFixed(2) + " " + WH_CX + " " + WH_CY + ")");
      const mid = Math.PI + slots[i] * Math.PI;
      const tg = wheel.querySelector("#tg-pax-" + i);
      const hw = (tg.offsetWidth || 34) / 2, hh = (tg.offsetHeight || 24) / 2;
      const cs = Math.cos(mid), sn = Math.sin(mid);
      const rr = TAG_PAD + hw * Math.abs(cs) + hh * Math.abs(sn);
      const x = WH_CX + rr * cs;
      const y = WH_CY + rr * sn;
      tg.style.transform =
        "translate(calc(" + x.toFixed(1) + "px - 50%), calc("
        + y.toFixed(1) + "px - 50%))";
      acc += vals[i];
    });
  }
  PARTS[key].forEach((p, i) => {
    rollCell(document.getElementById("kv-" + key + "-" + i),
             key + "/" + i, vals[i], x => un(x, 1) + " %",
             delay + i * 50);
  });
}

function un(x, n) { return x.toFixed(n).replace(".", ","); }

function cellValue(key, step) {
  return atStep(key, step);
}

function cellLabel(key) {
  return CELL_LABEL[key];
}

/* La base de la répartition des passagers — la part des courses qui
   déclarent le champ — est dite par le sous-titre de sa case, dans PAINT.
   Un troisième arc « ? » aurait été plus visible, mais il aurait changé la
   question : la jante répondrait « que sait-on des passagers » au lieu de
   « combien de passagers », et à 4 h, où 40 % des courses ne déclarent rien,
   cet arc aurait écrasé les deux autres. La base bouge autant que ce qu'elle
   qualifie, de 60 % à 90 % des courses selon l'heure. */

/* La série de la case sur le cycle entier, mise en cache : elle ne change
   qu'avec le cycle, les deux cases lisant META.city et non le binaire. */
const SPARK = {};
function cellSeries(key) {
  const ck = key;
  if (!SPARK[ck]) {
    const n = stepsOf("hour");
    const out = new Array(n);
    for (let i = 0; i < n; i++) { out[i] = cellValue(key, i); }
    SPARK[ck] = out;
  }
  return SPARK[ck];
}


/* Plus de lecture du binaire ici. Les deux cases lisent META.city, qui porte
   déjà les séries de la ville calculées par nyc_live._city() ; la somme zone
   par zone ne servait qu'à la case liée au panneau, et elle parcourait
   231 x 168 entiers par pas. */

/* La course du compteur et le décalage entre cases suivent le pas du cycle,
   au lieu d'être deux constantes.

   Le pas vaut 1 700 ms sur la journée et la semaine, 3 400 ms sur l'année.
   La semaine a compté 168 pas de 243 ms, et une course fixe de 420 ms n'y
   finissait jamais avant le pas suivant : le nombre restait une texture
   mouvante au lieu de se poser. Le plafond reste 420 ms, qui est le bon
   rythme quand le pas en laisse la place ; sous un pas de 700 ms, la course
   prend six dixièmes du pas et le nombre se lit encore. */
function rollMs() { return Math.min(420, META.cycles[S.scope].ms * 0.6); }
function stagger() { return Math.min(70, META.cycles[S.scope].ms * 0.12); }
const SOFT = window.matchMedia
  && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

/* Dernière valeur atteinte par case, et animation en cours : sans la
   première, le compteur repartirait de l'arrivée précédente affichée, qui
   peut être un état intermédiaire si le pas change pendant la course. */
const LAST = {}, ANIM = {};

/* Compte de l'ancienne valeur à la nouvelle. `render` fait le texte, ce qui
   garde ici la même mise en forme qu'ailleurs — francs, miles, pourcentage —
   sans que cette fonction ait à savoir laquelle.

   `to` est un nombre, ou un tableau quand la case porte deux séries. Les
   deux termes comptent alors ensemble et la ligne arrive d'un seul
   mouvement ; recomposée terme par terme, elle se lirait comme deux cases
   mal alignées. */
/* `paint` remplace la pose du texte quand la case n'est pas un bout de
   typographie : un <text> de SVG, ou les segments du taximètre. Sans lui,
   rollCell ajoutait un <span> là où il n'a pas de sens. */
function rollCell(el, key, to, render, delay, paint) {
  let put;
  if (paint) {
    put = v => paint(el, render(v));
  } else {
    let span = el.firstElementChild;
    if (!span) { span = document.createElement("span"); el.appendChild(span); }
    put = v => { span.textContent = render(v); };
  }
  const many = Array.isArray(to);
  const from = LAST[key] === undefined ? to : LAST[key];
  LAST[key] = to;
  if (ANIM[key]) { cancelAnimationFrame(ANIM[key]); ANIM[key] = 0; }
  const same = many ? from.every((x, i) => x === to[i]) : from === to;
  if (same || SOFT) { put(to); return; }
  const mix = e => many ? from.map((x, i) => x + (to[i] - x) * e)
                        : from + (to - from) * e;
  put(from);
  const t0 = performance.now() + delay;
  /* La durée est figée au départ de la course : la relire à chaque trame
     ferait changer la vitesse en plein vol si le cycle change. */
  const ms = rollMs();
  const tick = now => {
    /* Avant t0 la fraction est nulle : c'est ainsi que se fait l'attente de
       la case, sans minuteur à annuler si le pas change entre-temps. */
    const u = Math.max(0, Math.min(1, (now - t0) / ms));
    const e = 1 - Math.pow(1 - u, 3);
    put(mix(e));
    ANIM[key] = u < 1 ? requestAnimationFrame(tick) : 0;
  };
  ANIM[key] = requestAnimationFrame(tick);
}

/* Remplace le texte d'une case en croisant l'ancien et le nouveau. Rien ne
   bouge si le texte est le même : la distance moyenne et la zone la plus
   active tiennent souvent plusieurs pas, et les faire clignoter sans qu'elles
   changent dirait un changement qui n'a pas eu lieu. */
/* `html` n'est vrai que pour la case des paliers, dont le grand nombre porte
   deux morceaux de typographie différente — le montant et sa plage horaire.
   Le texte, lui, reste posé en textContent partout ailleurs. */
function setCell(el, text, html) {
  const cur = el.lastElementChild;
  const same = cur && (html ? cur.innerHTML === text : cur.textContent === text);
  if (same) { return; }
  const next = document.createElement("span");
  if (html) { next.innerHTML = text; } else { next.textContent = text; }
  next.className = "in";
  el.appendChild(next);
  /* Deux images : la première pose l'état d'entrée, la seconde le relâche.
     Poser et retirer la classe dans la même image ne déclencherait aucune
     transition — le navigateur n'aurait jamais rendu l'état de départ. */
  requestAnimationFrame(() => requestAnimationFrame(() => {
    next.classList.remove("in");
    if (cur) {
      cur.classList.add("out");
      cur.addEventListener("transitionend", () => cur.remove(), { once: true });
      /* Filet : une transition sur un onglet caché ne se termine jamais, et
         les sortants s'empileraient derrière l'entrant. */
      setTimeout(() => cur.remove(), 600);
    }
  }));
}


/* Ce qui remplit chaque case. Les quatre objets ne partagent que leur titre ;
   leur corps n'a rien en commun, donc le dispatch est une table et non une
   suite de conditions. */
const PAINT = {
  mph: setDial,
  fare: setMeter,
  pax: (cell, step, delay) => setParts("pax", step, delay),
  dist: setNav,
};

/* Un autre quartier : les séries et les bornes des arcs sont les siennes. */
function onZone() {
  for (const k in SPARK) { delete SPARK[k]; }
  for (const k in RANGE) { delete RANGE[k]; }
  onState();
}
const onHoverZone = onZone;

let KDIR = "out";
function onState() {
  /* Départs ou arrivées : d'autres séries, donc d'autres bornes. */
  if ((S.dir || "out") !== KDIR) {
    KDIR = S.dir || "out";
    for (const k in SPARK) { delete SPARK[k]; }
    for (const k in RANGE) { delete RANGE[k]; }
  }
  /* Les arcs de la jante suivent la même durée que les compteurs. */
  document.documentElement.style.setProperty("--arc", rollMs() + "ms");
  CELLS.forEach((key, rank) => {
    const cell = document.getElementById("c-" + key);
    const delay = rank * stagger();
    setCell(cell.querySelector(".k-lab"), cellLabel(key));
    PAINT[key](cell, S.hour == null ? ALL : S.hour, delay);
  });
}
</script>
"""

# ---------------------------------------------------------------------------
# Composant 2 — la carte à pics
# ---------------------------------------------------------------------------
_MAP = r"""
<script src="https://unpkg.com/deck.gl@8.9.36/dist.min.js"></script>
<div id="map" style="position:absolute; inset:0;"></div>
<script>
let deckgl = null;

/* La carte a deux villes, une par thème, et le sol de chacune est celui de
   la page : le bloc n'est pas une fenêtre posée sur le tableau de bord, c'est
   le tableau de bord qui se soulève. Le socle est donc laissé au `C.bg` du
   socle commun, et ce qui change ici est la ville dessus.

   Les deux rampes finissent sur l'ambre, qui dit partout la valeur haute. Ce
   qui s'inverse est le bas : la nuit part du violet sourd et monte vers la
   lumière, le jour part de la pierre et descend vers l'ambre brûlé. Dans les
   deux cas la zone la plus active est la plus contrastée du sol — et le bas
   de la rampe reste à l'écart de ce sol, sans quoi les zones éteintes de
   trois heures du matin s'effaceraient au lieu de se montrer basses. */
const NIGHT = CFG.mode === "dark";

/* Hauteur de la plus haute colonne, en mètres. */
const TOP_M = 9000;

/* Les colonnes comptent des blocs, elles ne mesurent plus une proportion.
   Avant, la hauteur valait (valeur - minimum) / amplitude : une échelle
   relative, et donc illisible, parce que l'écart entre zones est énorme. Au
   pas le plus chargé du cycle horaire, le pic fait 465,3 courses/h et la
   zone médiane 0,75 — un rapport de 617. Sur neuf kilomètres de colonne,
   la zone médiane faisait onze mètres, et les deux cents zones du bas se
   confondaient en une croûte au ras du sol.

   Un bloc vaut donc une quantité nommée, et l'arrondi est fait au supérieur :
   toute zone qui a au moins une course garde un bloc entier. Rien ne
   disparaît sous le seuil du pixel, et l'œil compte au lieu d'estimer.

   Les trois unités sont choisies pour que le pic tienne autour de trente
   blocs dans les trois mesures — 33 pour les courses, 31 pour la recette,
   33 pour la distance. Un bloc garde ainsi la même hauteur quelle que soit
   la mesure et quel que soit le cycle, ce qu'une échelle relative interdit.

   La contrepartie est assumée : au pas le plus chargé, 208 zones sur 259 se
   retrouvent à un seul bloc. On gagne la visibilité du bas de l'échelle, on
   y perd la discrimination. C'est l'inverse exact du défaut précédent. */
const UNIT = { trips: 20, revenue: 1500 };
const UNIT_LABEL = { trips: "20 courses/h", revenue: "1 500 $/h" };
const MAX_BLOCKS = 34;
const BLOCK_M = TOP_M / MAX_BLOCKS;

function blocksOf(real, measure) {
  if (!(real > 0)) { return 0; }
  return Math.ceil(real / UNIT[measure]);
}

const RAMP = NIGHT ? { a: [58, 54, 67], b: [226, 172, 70] }
                   : { a: [168, 164, 178], b: [169, 116, 26] };

/* L'arête sépare deux faces de même teinte. De nuit elle est une lumière, de
   jour un trait d'ombre : la même arête en blanc disparaîtrait sur la pierre
   pâle. */
const EDGE = NIGHT ? [255, 255, 255, 30] : [28, 26, 32, 46];

/* Une lumière rasante donne le relief : c'est l'éclairage qui fait lire une
   hauteur, une couleur seule se lit comme une tache. L'effet est construit
   une fois deck.gl chargé, et seulement si la version en place l'expose. */
function lighting() {
  if (!deck.LightingEffect || !deck.DirectionalLight || !deck.AmbientLight) {
    return [];
  }
  /* De nuit, une rasante marquée : c'est elle qui sculpte la ville dans le
     noir. De jour, le ciel ouvert — l'ambiante porte, la rasante ne fait plus
     que poser les flancs, sinon les faces éclairées brûlent sur le sol pâle. */
  return [new deck.LightingEffect({
    amb: new deck.AmbientLight({ color: NIGHT ? [255, 248, 232] : [255, 253, 248],
                                 intensity: NIGHT ? 1.05 : 1.02 }),
    key: new deck.DirectionalLight({ color: NIGHT ? [255, 240, 214] : [255, 250, 238],
                                     intensity: NIGHT ? 1.9 : 0.95,
                                     direction: [-1.2, -2.6, -1.8] }),
  })];
}

/* Staten Island et Newark sont hors du cadre utile : ils étirent l'emprise
   d'un bon tiers pour une poignée de courses, et la ville se retrouverait
   deux fois trop petite au milieu du noir. */
const OFF_FRAME = new Set(["Staten Island", "EWR"]);

/* Le cadrage est calculé, pas écrit : le bloc change de largeur avec la
   grille et avec la fenêtre, et une échelle en dur se décroche aussitôt.
   fitBounds raisonne en vue de dessus et sans rotation, alors que la carte
   est inclinée à 50 degrés : le sol fuit vers l'horizon et le cadre couvre
   beaucoup plus de terrain qu'une vue de dessus, si bien que la ville
   flottait au milieu du noir. Les quatre cinquièmes de niveau repris sont la
   correction de cette perspective — pas une marge de confort. */
function fitted() {
  const el = document.getElementById("map");
  let w = 180, s = 90, e = -180, n = -90;
  for (const z of META.zones) {
    if (OFF_FRAME.has(z.borough)) { continue; }
    for (const pt of z.polygon) {
      if (pt[0] < w) { w = pt[0]; }
      if (pt[0] > e) { e = pt[0]; }
      if (pt[1] < s) { s = pt[1]; }
      if (pt[1] > n) { n = pt[1]; }
    }
  }
  const vp = new deck.WebMercatorViewport({
    width: el.clientWidth || 600, height: el.clientHeight || 400 });
  const fit = vp.fitBounds([[w, s], [e, n]], { padding: 0 });
  /* Le centre de l'emprise tombe à l'est de Manhattan — le Queens est large
     et tire la boîte de ce côté. Un demi-dixième de degré vers l'ouest et un
     peu vers le sud ramènent dans le cadre ce qui porte la lecture. */
  return { longitude: fit.longitude - 0.03, latitude: fit.latitude - 0.012,
           zoom: fit.zoom + 0.8, pitch: CFG.view.pitch,
           bearing: CFG.view.bearing };
}

function boot() {
  deckgl = new deck.DeckGL({
    container: "map",
    initialViewState: fitted(),
    controller: true,
    effects: lighting(),
    onHover: info => {
      if (!info || !info.object) { tipAt(0, 0, null); return; }
      const d = info.object;
      /* L'infobulle énonce l'unité : sans elle, une pile de blocs se compte
         mais ne se traduit pas. */
      tipAt(info.x, info.y, "<b>" + d.name + "</b><br>" + d.borough + " · "
            + fmt(scaled(d.i, S.step, S.scope, S.measure), S.measure)
            + "<br>" + d.n + (d.n === 1 ? " bloc" : " blocs")
            + " · 1 bloc = " + UNIT_LABEL[S.measure]);
    },
    layers: [],
  });
  /* Un ResizeObserver et non l'évènement `resize` de la fenêtre : au moment
     de boot(), l'iframe peut n'avoir aucune dimension, et le cadrage se
     ferait alors sur les valeurs de secours. L'observateur se déclenche dès
     qu'une taille réelle existe, puis à chaque changement. */
  const el = document.getElementById("map");
  if (window.ResizeObserver) {
    new ResizeObserver(() => {
      if (el.clientWidth && el.clientHeight) {
        deckgl.setProps({ initialViewState: fitted() });
      }
    }).observe(el);
  }
  frame();
}

function onState() { /* la boucle d'animation suit d'elle-même */ }

/* Les hauteurs sont interpolées entre le pas courant et le suivant : à un pas
   d'une seconde, une montée instantanée saccade. L'interpolation est faite
   ici et non par les transitions de deck.gl, qui repartiraient de zéro à
   chaque changement de cycle ou de mesure. */
function frame() {
  if (deckgl && META) {
    const t = phase();
    /* Le compte de blocs se prend sur la valeur interpolée, et non l'inverse :
       un bloc paraît ou s'efface quand la zone franchit son seuil, ce qui
       garde la pile entière à tout instant. Interpoler des hauteurs donnerait
       des fractions de bloc, donc des piles qu'on ne peut plus compter. */
    const sc = META.cycles[S.scope].scales[S.measure];
    const rows = META.zones.map((zone, i) => {
      const a = value(i, S.step, S.scope, S.measure);
      const b = value(i, S.step + 1, S.scope, S.measure);
      const n = blocksOf((a + (b - a) * t) * sc, S.measure);
      return { ...zone, i: i, n: n, v: Math.min(1, n / MAX_BLOCKS) };
    });
    deckgl.setProps({ layers: [new deck.PolygonLayer({
      id: "zones", data: rows, extruded: true, filled: true, pickable: true,
      getPolygon: d => d.polygon,
      getElevation: d => d.n * BLOCK_M,
      /* Rampe en puissance : la racine remonte les zones moyennes, qui
         resteraient autrement indistinctes du fond. Elle suit le compte de
         blocs, pour que la teinte et la hauteur disent la même chose. */
      getFillColor: d => {
        const u = Math.pow(d.v, 0.45);
        return [RAMP.a[0] + u * (RAMP.b[0] - RAMP.a[0]),
                RAMP.a[1] + u * (RAMP.b[1] - RAMP.a[1]),
                RAMP.a[2] + u * (RAMP.b[2] - RAMP.a[2]), 234];
      },
      getLineColor: EDGE,
      lineWidthMinPixels: 0.5,
      material: NIGHT ? { ambient: 0.38, diffuse: 0.78, shininess: 28,
                          specularColor: [72, 66, 54] }
                      : { ambient: 0.62, diffuse: 0.52, shininess: 14,
                          specularColor: [206, 202, 194] },
      updateTriggers: { getElevation: [S.scope, S.measure, S.step, t],
                        getFillColor: [S.scope, S.measure, S.step, t] },
    })] });
  }
  requestAnimationFrame(frame);
}
</script>
"""


# ---------------------------------------------------------------------------
# Composant 2 bis — la ville en maquette, un taxi par course
# ---------------------------------------------------------------------------
_CITY = r"""
<script src="https://unpkg.com/deck.gl@8.9.36/dist.min.js"></script>
<div id="city" style="position:absolute; inset:0;"></div>
<div id="flowkey" style="position:absolute; right:10px; top:10px; z-index:9;
     display:none; flex-direction:column; align-items:flex-end; gap:5px;
     font:11px 'Source Sans Pro', system-ui, sans-serif; color:#e8e6e3;">
  <div class="fk-seg"><button data-d="leger">Léger</button><button data-d="doux">Doux</button><button data-d="moyen">Moyen</button><button data-d="dense">Dense</button></div>
  <div class="fk-seg"><button data-v="54">Relief</button><button data-v="30">Mi-relief</button><button data-v="0">À plat</button></div>
  <div class="fk-scale"></div>
</div>
<style>
  #flowkey .fk-seg { display:inline-flex; border:1px solid rgba(232,230,227,.25); border-radius:5px; overflow:hidden;
                     background:rgba(18,16,14,.75); }
  #flowkey button { font:inherit; padding:3px 9px; border:0; background:transparent; color:#8b8794; cursor:pointer; }
  #flowkey button[aria-pressed="true"] { background:#e8e6e3; color:#12100e; }
  /* La rampe de couleur cachait le nom du Bronx ; la clé du bas dit déjà ce que vaut la clarté. */
  #flowkey .fk-scale { display:none; align-items:center; gap:6px; background:rgba(18,16,14,.75);
                       padding:3px 7px; border-radius:4px; color:#b5b0a8; }
  #flowkey .fk-scale i { display:block; width:64px; height:6px; border-radius:2px; }
</style>
<script>
var PITCH = 30;
document.querySelectorAll("#flowkey button").forEach(b => b.onclick = () => {
  if (b.dataset.m) { FLOWMODE = b.dataset.m; }
  if (b.dataset.d) { setDose(b.dataset.d); }
  if (b.dataset.v) { PITCH = +b.dataset.v; deckgl.setProps({ initialViewState: fitted() }); }
  flowKey();
});
</script>
<div id="signs" style="display:none; position:absolute; inset:0; pointer-events:none;
     overflow:hidden;"></div>
<style>
  /* L'étiquette d'un trajet.

     Les cartes n'encadrent pas leurs noms : elles posent le texte sur le
     fond et lui donnent un halo sombre pour le décoller, et c'est tout.
     Le cadre, l'ombre portée et le fond flouté de la version précédente
     étaient du vocabulaire d'interface, pas de cartographie — d'où
     l'impression de vignette collée sur la ville.

     Un halo plutôt qu'un contour franc : trois ombres faibles empilées
     font un voile, là où un trait net ferait un pochoir. */
  #signs .sign { position: absolute; transform: translate(-50%, -100%);
                 font-family: Archivo, "Helvetica Neue", Arial, sans-serif;
                 white-space: nowrap; will-change: transform, left, top;
                 display: flex; flex-direction: column; align-items: center;
                 opacity: 0.94;
                 text-shadow: 0 0 3px rgba(8,7,10,0.95),
                              0 0 6px rgba(8,7,10,0.8),
                              0 1px 2px rgba(8,7,10,0.9); }
  /* Un voile, pas un cadre : assez de fond pour que le texte tienne sur
     un toit clair, pas assez pour faire une vignette posée sur la ville.
     Ni bordure ni ombre portée. */
  #signs .card { display: flex; flex-direction: column; align-items: center;
                 gap: 0; padding: 3px 7px 4px; border-radius: 2px;
                 background: rgba(10,9,12,0.4); }
  #signs .from { font-size: 7.5px; font-weight: 500; letter-spacing: 0.1em;
                 line-height: 1.3; text-transform: uppercase;
                 color: rgba(242,239,230,0.46); }
  /* « vers » dit le sens là où une flèche demandait d'être interprétée.
     Plus petit et plus éteint que le nom qu'il relie : c'est une liaison
     grammaticale, pas une donnée. */
  #signs .from i { font-style: normal; font-size: 6.5px; font-weight: 500;
                   letter-spacing: 0.08em; margin-left: 3px;
                   text-transform: lowercase;
                   color: rgba(242,239,230,0.34); }
  #signs .to { font-size: 9.5px; font-weight: 700; letter-spacing: 0.08em;
               line-height: 1.3; text-transform: uppercase;
               color: rgba(242,239,230,0.95); }
  #signs .min { font-size: 10px; font-weight: 600; line-height: 1.35;
                font-variant-numeric: tabular-nums;
                color: rgba(242,239,230,0.78); }
  #signs .min b { font-weight: 500; font-size: 8px; margin-left: 2px;
                  color: rgba(242,239,230,0.45); }
  /* Le fil et son point gardent la couleur de la durée : c'est le seul
     endroit coloré de l'étiquette, et il touche la voiture. */
  #signs .wire { width: 1px; height: 10px; background: currentColor;
                 opacity: 0.6; }
  #signs .dot { width: 3px; height: 3px; margin-top: -1px;
                border-radius: 50%; background: currentColor; }
  /* De jour, tout s'inverse : le halo éclaircit au lieu d'assombrir, le
     voile est clair, et l'encre devient sombre. Sans cela l'étiquette
     restait ivoire sur un sol beige. */
  #signs.day .sign { text-shadow: 0 0 3px rgba(248,246,242,0.95),
                                  0 0 6px rgba(248,246,242,0.85),
                                  0 1px 2px rgba(248,246,242,0.9); }
  #signs.day .card { background: rgba(248,246,242,0.46); }
  #signs.day .from { color: rgba(46,44,60,0.58); }
  #signs.day .from i { color: rgba(46,44,60,0.42); }
  #signs.day .to { color: rgba(24,22,34,0.95); }
  #signs.day .min { color: rgba(40,38,52,0.82); }
  #signs.day .min b { color: rgba(40,38,52,0.52); }
</style>
<script>
/* Deux mille six cents gratte-ciel posent le sol, et au-dessus la carte
   répond à une seule question : depuis ce secteur, combien de temps pour
   aller partout ailleurs.

   Elle a d'abord montré les flux, une voiture par course. Mais le Sankey
   d'à côté montre les mêmes flux, et mieux : deux dessins qui disent la
   même chose font croire à deux mesures. Ce que la carte sait faire et que
   lui ne peut pas, c'est la géographie du temps — quel secteur est loin,
   lequel est près, et de combien ça change entre cinq heures et dix-huit
   heures.

   La forme est celle d'une isochrone, qui est la forme cartographique faite
   pour cette question : un point de départ, et le reste du plan coloré par
   le temps qu'il faut pour l'atteindre. Par-dessus, huit itinéraires à la
   manière d'un GPS — liseré sombre, tracé coloré, une voiture dessus — et
   le nombre de minutes écrit à l'arrivée.

   Les tours prennent la couleur du sol de leur secteur : le relief ne vient
   que de la lumière. Les seules couleurs franches sont celles du temps, et
   le jaune du taxi.
*/
const NIGHT = CFG.mode === "dark";

/* À l'échelle, une tour de 400 m sur une vue qui porte 25 km fait un pixel.
   On garde les emprises et les hauteurs réelles mais on les grossit, comme
   une maquette. */
const EXAG = 3.2, FOOT = 2.4;
const ALT = 950;              /* altitude des noms de secteurs             */
/* Un tracé de GPS est un calque posé sur la ville, pas un objet qui s'y
   cache derrière une tour : altitude basse, et depthTest coupé pour qu'il
   passe devant tout. */
const ROAD_Z = 150;
/* Le plus long trajet du pas met ce temps à être parcouru de bout en bout
   par son train de flèches. C'est l'étalon, partagé par les quatorze
   voies : toutes les autres en mettent d'autant moins, donc deux trains
   qui filent côte à côte se comparent.

   Six secondes et non deux : à deux secondes les quatorze trains filaient
   tous à la fois et la carte devenait agitée. Ce qui porte la donnée est
   le rapport des vitesses entre deux voies, pas la vitesse elle-même, et
   ce rapport se lit mieux au pas du ruban qu'à celui d'un jeu. */
const ETALON_MS = 15000;
/* Le temps d'écran d'une minute de trajet. C'est une constante, et non une
   part de la plus longue liaison du pas : rapportée au pas, une heure de
   pointe où tout ralentit se serait réaffichée exactement comme une heure
   creuse, puisque tout aurait grandi ensemble. À durée doublée, la voiture
   met donc deux fois plus longtemps à faire sa route — et comme sa route
   ne change pas de longueur, elle roule deux fois moins vite. */
const MIN_MS = 520;
const ROUTE_N = 32;           /* points par voie                           */

/* Distance d'une pastille à sa voie, en part de la longueur du trajet. Les
   minutes se lisent à côté du trait qu'elles décrivent, et non au bout :
   au bout, les deux sens se superposaient et il fallait savoir lequel
   était au-dessus. */
const PILL_OFF = 0.11, PILL_AT = 0.62;
/* La case de l'icône, en pixels d'écran. Le triangle n'a plus d'épaisseur
   de voie à remplir : il est le tracé, donc il garde la même taille d'un
   bout à l'autre de la carte. */
const ARROW_BOX = 8;
/* Le triangle peint est long de 46/64 de sa case, et les marqueurs sont
   espacés d'une fois et demie cette longueur : un chapelet, et non une
   bande pleine. */
const ARROW_RUN = 42 / 64;
const ARROW_GAP = 1;
/* Le taxi, à la taille qu'il avait du temps de la nuée. */
const TAXI_BOX = 15;
/* Le taxi en volume est modelé en mètres, comme une vraie voiture, puis
   agrandi : à ce cadrage un pixel vaut une trentaine de mètres, donc une
   berline de cinq mètres ferait un sixième de pixel. L'échelle est ce qui
   la ramène à la taille d'un objet qu'on voit. */
const TAXI_SCALE = 132;
/* Combien de taxis par trajet, et où. Ils ne roulent plus : un taxi
   garé à mi-chemin tient son étiquette à distance des six autres, là où
   sept voitures en mouvement finissaient toutes par se retrouver au départ
   commun, étiquettes empilées. C'est le chapelet qui porte maintenant le
   mouvement et le sens. */
const CARS_PER = 1;
/* D'où part la voiture à chaque tour. Le premier tiers du trajet est le
   plus encombré — les sept liaisons y sortent du même secteur — et c'est
   celui qu'on lui épargne. */
const CARS_FROM = 0.34;
/* L'écart entre deux taxis du même convoi, en part du trajet. */
const CARS_GAP = 0.085;
/* Le pas des triangles ne se convertit pas avec le même change que les
   distances en travers : posés à plat, ils sont comprimés le long du
   trajet par l'inclinaison de la vue. La valeur est mesurée sur la
   planche, et prise un peu serrée : deux triangles qui se recouvrent ne se
   voient pas, deux triangles qui s'écartent font des pointillés. */
const ARROW_DEG = 1 / 4000;
/* Le cap de la vue. La ville est tournée pour que Manhattan tienne en
   diagonale ; les voitures s'en servent pour savoir de quel côté elles
   roulent à l'écran. */
const VIEWBEAR = -29;
const KLAT = Math.cos(40.75 * Math.PI / 180);

/* Les sept secteurs dessinés par un sol. Staten Island en est absent — six
   courses par jour. JFK et LaGuardia sont deux secteurs de plus, sans sol :
   leur zone tombe dans le polygone du Queens. Ils ont un nœud chacun, que
   la maquette range après ses neuf secteurs (CITY.air.node), et leurs
   indices prennent la suite : AIRS. Newark n'en est pas — les taxis jaunes
   n'y chargent pas, trois courses sur toute la période. */
const SECTORS = [0, 1, 2, 3, 4, 5, 6];
let AIRNODE = [], AIRS = [];

/* La position d'un nœud. Les neuf secteurs la lisent dans CITY.lonlat, les
   deux aéroports dans CITY.air : leurs indices prennent la suite. */
function nodeAt(i) {
  return i < CITY.lonlat.length ? CITY.lonlat[i]
                                : AIRNODE[i - CITY.lonlat.length].lonlat;
}

/* Le ruban et la carte nomment les mêmes neuf zones : ils en prennent donc
   la même couleur, à deux intensités. Le ruban la porte pleine — entre neuf
   nœuds, la couleur est sa seule distinction. La carte la ramène vers le
   gris violacé de la maquette, parce que le jaune des taxis doit rester la
   seule couleur vive au-dessus du sol. Même teinte des deux côtés : on
   reconnaît une zone d'un bloc à l'autre sans relire son nom. */
const SLAB = [116, 112, 138];
const MUTE = 0.72;
let TINT = null;

function rgb(hex) {
  const h = String(hex).replace("#", "");
  return [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16),
          parseInt(h.slice(4, 6), 16)];
}
/* Le sol de la carte est le fond de la page : le bloc n'est pas une fenêtre
   posée sur le tableau de bord, c'est le tableau de bord qui se soulève. */
const SCENE_BG = rgb(C.bg);
const GROUND_A = 46 / 255;
/* Le jour, la terre est une ardoise et l'eau garde le clair de la page : le
   jaune des flux se lit par contraste, comme la nuit. */
const LAND = [156, 156, 175];
const LIFT = NIGHT ? [152, 148, 174] : [134, 132, 152];
const LIFT_K = NIGHT ? [0.52, 0.34] : [0.88, -0.30];

/* Les deux dessins sont faits dans un canvas, pas chargés : une image
   venue d'ailleurs aurait demandé un hôte.

   Le triangle d'abord. Il ne borde plus une bande : il **est** le tracé.
   Un chapelet de marqueurs fins dit le chemin et le sens à l'arrêt, sur
   une image fixe, là où un trait plein ne dit que le chemin — et là où
   deux bandes épaisses, une par sens, mangeaient la ville.
   `mask: true` : la forme est un pochoir blanc, et c'est la couche qui lui
   donne sa couleur.

   La voiture ensuite, vue de dessus, dans sa propre case. Elle n'est pas
   un pochoir : elle a sa carrosserie, son pare-brise et sa lunette, donc
   elle garde ses couleurs. Elle n'est pas jaune — le jaune du taxi est
   déjà celui du point de départ et de l'accent de l'interface, et une
   nuée jaune était précisément ce que ce bloc a cessé de montrer. */
/* Le taxi en volume.

   La maquette est faite de boîtes extrudées ; la voiture l'est aussi, pour
   qu'elle appartienne à la même ville. Huit sommets par caisse, six faces,
   des normales à plat : les facettes prennent la lumière de la scène comme
   les toits des tours, et c'est l'ombrage qui donne le relief — pas un
   dessin.

   Les cotes sont en mètres, la voiture pointe vers +x, et z part du sol.
   Dans la matrice de SimpleMeshLayer, l'orientation [tangage, lacet,
   roulis] envoie l'axe +x du modèle sur (cos lacet, sin lacet, 0) : le cap
   est donc le **lacet**, et le modèle est bien à z vers le haut. Pris pour
   un roulis, le cap couchait la voiture sur le flanc. */
function boxMesh(x0, x1, y0, y1, z0, z1) {
  const P = [], N = [], I = [];
  const face = (a, b, c, d, nx, ny, nz) => {
    const base = P.length / 3;
    for (const v of [a, b, c, d]) {
      P.push(v[0], v[1], v[2]);
      N.push(nx, ny, nz);
    }
    I.push(base, base + 1, base + 2, base, base + 2, base + 3);
  };
  const p = (x, y, z) => [x, y, z];
  face(p(x1, y0, z0), p(x1, y1, z0), p(x1, y1, z1), p(x1, y0, z1), 1, 0, 0);
  face(p(x0, y1, z0), p(x0, y0, z0), p(x0, y0, z1), p(x0, y1, z1), -1, 0, 0);
  face(p(x1, y1, z0), p(x0, y1, z0), p(x0, y1, z1), p(x1, y1, z1), 0, 1, 0);
  face(p(x0, y0, z0), p(x1, y0, z0), p(x1, y0, z1), p(x0, y0, z1), 0, -1, 0);
  face(p(x0, y0, z1), p(x1, y0, z1), p(x1, y1, z1), p(x0, y1, z1), 0, 0, 1);
  face(p(x0, y1, z0), p(x1, y1, z0), p(x1, y0, z0), p(x0, y0, z0), 0, 0, -1);
  return { P: P, N: N, I: I };
}

/* Un profil extrudé : la silhouette de la voiture vue de flanc, tirée en
   largeur. C'est ce qui donne un capot et un pare-brise inclinés, là où un
   empilement de caisses ne fait que des marches.

   Le profil doit être convexe : les deux flancs sont fermés en éventail
   depuis leur premier sommet. La voiture est donc faite de deux profils,
   le bas de caisse et l'habitacle, chacun convexe de son côté. */
function prismMesh(prof, y0, y1) {
  const P = [], N = [], I = [];
  const n = prof.length;
  const push = (x, y, z, nx, ny, nz) => {
    P.push(x, y, z); N.push(nx, ny, nz);
    return P.length / 3 - 1;
  };
  for (const side of [0, 1]) {
    const y = side ? y1 : y0, ny = side ? 1 : -1;
    const base = P.length / 3;
    for (const q of prof) { push(q[0], y, q[1], 0, ny, 0); }
    for (let k = 1; k < n - 1; k++) {
      if (side) { I.push(base, base + k, base + k + 1); }
      else { I.push(base, base + k + 1, base + k); }
    }
  }
  for (let k = 0; k < n; k++) {
    const a = prof[k], b = prof[(k + 1) % n];
    const dx = b[0] - a[0], dz = b[1] - a[1];
    const L = Math.hypot(dx, dz) || 1e-6;
    const nx = dz / L, nz = -dx / L;
    const i0 = push(a[0], y0, a[1], nx, 0, nz);
    const i1 = push(b[0], y0, b[1], nx, 0, nz);
    const i2 = push(b[0], y1, b[1], nx, 0, nz);
    const i3 = push(a[0], y1, a[1], nx, 0, nz);
    I.push(i0, i1, i2, i0, i2, i3);
  }
  return { P: P, N: N, I: I };
}

function mergeMesh(parts) {
  const P = [], N = [], I = [];
  for (const b of parts) {
    const base = P.length / 3;
    for (const v of b.P) { P.push(v); }
    for (const v of b.N) { N.push(v); }
    for (const v of b.I) { I.push(base + v); }
  }
  return {
    attributes: {
      positions: { size: 3, value: new Float32Array(P) },
      normals: { size: 3, value: new Float32Array(N) },
    },
    indices: { size: 1, value: new Uint16Array(I) },
  };
}

/* La voiture : une seule forme, d'une seule couleur.

   À dix-huit pixels de long, une vitre et quatre roues ne font pas une
   voiture détaillée : elles font trois taches sombres. Entre une maquette
   fouillée, qu'on ne verrait pas, et une silhouette franche, qui se lit,
   c'est la silhouette qui gagne — la ville autour est faite du même parti
   pris, des volumes nus que seule la lumière creuse.

   Le profil est celui d'une berline vue de flanc : nez plongeant, capot,
   pare-brise incliné, pavillon, lunette, coffre. */
const TAXI_HULL = mergeMesh([
  prismMesh([[-2.40, 0.30], [-2.14, 0.08], [2.14, 0.08], [2.40, 0.30],
             [2.40, 0.86], [1.18, 0.86], [0.70, 1.46], [-1.02, 1.46],
             [-1.52, 0.86], [-2.40, 0.86]], -0.90, 0.90),
]);

function arrowAtlas() {
  const c = document.createElement("canvas");
  c.width = 128; c.height = 64;
  const g = c.getContext("2d");
  g.fillStyle = "#ffffff";
  g.beginPath();
  g.moveTo(12, 20);
  g.lineTo(54, 32);
  g.lineTo(12, 44);
  g.closePath();
  g.fill();

  /* Le taxi vu de dessus, celui de la nuée d'avant : quatre roues, un
     pavillon, un pare-brise, et le jaune de la voiture. Il est couché sur
     le plan du sol comme les marqueurs, donc il tourne avec son cap. */
  g.save();
  g.translate(64, 0);
  g.fillStyle = "#2a241c";
  g.fillRect(14, 15, 11, 6); g.fillRect(14, 43, 11, 6);
  g.fillRect(39, 15, 11, 6); g.fillRect(39, 43, 11, 6);
  g.fillStyle = "#edad12";
  g.beginPath();
  if (g.roundRect) { g.roundRect(8, 19, 48, 26, 8); }
  else { g.rect(8, 19, 48, 26); }
  g.fill();
  g.fillStyle = "#30281e";
  g.fillRect(41, 23, 10, 18);
  g.fillStyle = "#8a6f3a";
  g.fillRect(20, 25, 16, 14);
  g.fillStyle = "#fff3cf";
  g.fillRect(27, 29, 7, 6);
  g.restore();
  return c;
}
const ATLAS = arrowAtlas();
/* Les feux du taxi : un petit arc devant (phares), un derrière (feux
   arrière). Deux icônes en masque, centrées sur le taxi, que deck.gl
   colore et tourne avec le cap. */
function lightsAtlas() {
  const c = document.createElement("canvas");
  c.width = 128; c.height = 64;
  const g = c.getContext("2d");
  g.strokeStyle = "#fff"; g.lineWidth = 7; g.lineCap = "round";
  g.beginPath(); g.arc(32, 32, 22, -0.75, 0.75); g.stroke();
  g.beginPath(); g.arc(96, 32, 22, Math.PI - 0.75, Math.PI + 0.75); g.stroke();
  return c;
}
const LIGHTS = lightsAtlas();
/* Le taxi vu de dessus, en un seul pictogramme rond, cap vers la droite :
   une caisse, sa bordure épaisse de même couleur, deux arcs pris dans la
   bordure (phares devant, feux derrière) et le panneau TAXI en barre au
   milieu. La nuit : caisse sombre, panneau et feux allumés, un halo minuscule
   devant et derrière. Le jour : caisse jaune, tout éteint. */
function taxiAtlas() {
  const c = document.createElement("canvas");
  c.width = 128; c.height = 64;
  const g = c.getContext("2d");
  const draw = (ox, night) => {
    const cx = ox + 32, cy = 32, body = night ? "#9a6f08" : "#f7b500";
    if (night) {
      const halo = (x, r, rgb, a) => {
        const h = g.createRadialGradient(x, cy, 0, x, cy, r);
        h.addColorStop(0, `rgba(${rgb},${a})`); h.addColorStop(1, `rgba(${rgb},0)`);
        g.fillStyle = h; g.beginPath(); g.arc(x, cy, r, 0, Math.PI * 2); g.fill();
      };
      halo(cx + 22, 9, "255,248,220", 0.55);
      halo(cx - 22, 7, "240,50,40", 0.45);
    }
    g.fillStyle = body; g.beginPath(); g.arc(cx, cy, 15, 0, Math.PI * 2); g.fill();
    g.lineWidth = 6; g.lineCap = "butt";
    g.strokeStyle = body; g.beginPath(); g.arc(cx, cy, 17, 0, Math.PI * 2); g.stroke();
    g.strokeStyle = night ? "#fffbe6" : "#cfc9bb";
    g.beginPath(); g.arc(cx, cy, 17, -0.62, 0.62); g.stroke();
    g.strokeStyle = night ? "#ff3b30" : "#7a2430";
    g.beginPath(); g.arc(cx, cy, 17, Math.PI - 0.55, Math.PI + 0.55); g.stroke();
    g.fillStyle = night ? "#ffe680" : "#5c4a1c";
    g.fillRect(cx - 3, cy - 9, 6, 18);
  };
  draw(0, true); draw(64, false);
  return c;
}
const TAXIS = taxiAtlas();
const TAXIS_MAP = { night: { x: 0, y: 0, width: 64, height: 64, anchorX: 32, anchorY: 32, mask: false },
                    day: { x: 64, y: 0, width: 64, height: 64, anchorX: 32, anchorY: 32, mask: false } };
const LIGHTS_MAP = { front: { x: 0, y: 0, width: 64, height: 64, anchorX: 32, anchorY: 32, mask: true },
                     rear: { x: 64, y: 0, width: 64, height: 64, anchorX: 32, anchorY: 32, mask: true } };
const MAPPING = { arrow: { x: 0, y: 0, width: 64, height: 64,
                           anchorX: 32, anchorY: 32, mask: true },
                  taxi: { x: 64, y: 0, width: 64, height: 64,
                          anchorX: 32, anchorY: 32, mask: false } };

/* Les repères des deux aéroports : un anneau, trois lettres, dans la
   couleur du secteur. Ils n'ont pas de sol à survoler, c'est donc l'anneau
   qui reçoit le survol et fait d'eux le départ. */
let AIRPORTS = [];

/* Le gris des marqueurs de direction. Ils sont le tracé : assez clairs
   pour se détacher du sol de nuit, assez éteints pour que la ville reste
   la chose la plus visible de la carte. */
const ARROW_RGB = [128, 128, 128];

let CITY = null, GROUND = null, SPACED = null;
let RIDE = null, TIMES = {}, STATIC = [];
let deckgl = null, VIEWSTATE = null, LABEL_POS = null, started = 0;

/* Le secteur de départ. Midtown par défaut : c'est celui qui échange avec
   tous les autres, donc celui qui a le plus à dire au premier regard. Le
   survol d'une zone en change. */
let FOCUS = 1, SECNAME = [], ROUTES = [], TMIN = 0, TMAX = 1, BAND = {};
let SIG = "";

/* Le secteur d'un index, au nom qu'emploient les agrégats : les neuf de la
   maquette, puis les aéroports. */
function secNames() {
  return CITY.order.concat(AIRNODE.map(n => n.area));
}

/* Les temps de trajet entre le secteur de départ et les autres, dans les
   deux sens, au moment courant du cycle.

   Les deux sens parce qu'ils ne durent pas pareil : à 8 h, Airports vers
   Midtown prend 47,9 min et Midtown vers Airports 31,5. Une heure et demie
   aller-retour, dont un tiers tient au seul sens de la course. Une carte
   qui n'en montrerait qu'un mentirait sur la moitié du trajet.

   Interpolés entre deux pas et non pris au pas courant. Le ruban glisse,
   les cadrans glissent ; une carte dont les durées sautaient d'un coup à
   chaque changement de pas jurait avec le reste du dashboard. Les minutes
   montent donc graduellement, et la couleur des tracés avec elles.

   La médiane et non la moyenne : la distribution des durées penche à
   droite, et une poignée de courses prises dans un bouchon — ou un compteur
   oublié une heure — déplace la moyenne d'une liaison sans décrire aucun
   trajet réel. Sur Airports vers Midtown à 8 h, la moyenne dit 51,3 min et
   la médiane 47,9. */
function timesAround(name) {
  const n = stepsOf(S.scope);
  const i = ((S.step % n) + n) % n, j = (i + 1) % n, t = phase();
  const out = {};
  for (const f of META.flows[S.scope] || []) {
    if (!f.m) { continue; }
    const away = f.s === name && f.t !== name;
    const back = f.t === name && f.s !== name;
    if (!away && !back) { continue; }
    const key = away ? f.t : f.s;
    const o = out[key] || (out[key] = {});
    o[away ? "ab" : "ba"] = {
      min: f.m[i] + (f.m[j] - f.m[i]) * t,
      trips: f.v[i] + (f.v[j] - f.v[i]) * t,
    };
  }
  return out;
}

/* Un secteur peut-il servir de départ. Staten Island n'en est pas : six
   courses par jour, et ses rares liaisons portent des durées de deux heures
   et demie qui écraseraient toute l'échelle. */
/* Le volume de chaque liaison d'un secteur sur tout le cycle, dans les
   deux sens.

   Les destinations dessinées en sortent, et non du pas courant : le Bronx
   compte six liaisons sur la journée mais neuf courses dans son heure la
   plus forte, donc un filtre au pas en effaçait cinq sur six et la carte
   donnait à lire un secteur qui ne parle qu'à Harlem. La géographie d'un
   secteur ne change pas d'une heure à l'autre ; ce qui change est le
   volume, et c'est la largeur du trait qui le porte. */
function linkVolumes(name) {
  const tot = {};
  for (const f of META.flows[S.scope] || []) {
    if (!f.m) { continue; }
    const away = f.s === name && f.t !== name;
    const back = f.t === name && f.s !== name;
    if (!away && !back) { continue; }
    const key = away ? f.t : f.s;
    const o = tot[key] || (tot[key] = { ab: 0, ba: 0 });
    let sum = 0;
    for (const v of f.v) { sum += v; }
    o[away ? "ab" : "ba"] = sum;
  }
  return tot;
}

function canFocus(s) {
  const vol = linkVolumes(SECNAME[s] || "");
  let k = 0;
  for (const key in vol) {
    if (vol[key].ab >= 1 && vol[key].ba >= 1) { k++; }
  }
  return k >= 3;
}

/* La rampe des trois couleurs du trafic : le vert du plus court trajet,
   l'ambre du milieu, le rouge du plus long. Interpolée entre deux bornes
   voisines seulement — du vert au rouge en une seule marche, on passe par
   un brun qui ne dit rien. */
function ramp(u) {
  const st = CFG.ramp;
  const v = Math.max(0, Math.min(1, u));
  const k = v <= 0.5 ? 0 : 1;
  const t = v <= 0.5 ? v * 2 : (v - 0.5) * 2;
  const a = rgb(st[k]), b = rgb(st[k + 1]);
  return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t,
          a[2] + (b[2] - a[2]) * t];
}

/* Où tombe un secteur entre le plus court et le plus long trajet.
   undefined quand il n'est pas desservi à ce pas.

   La table est celle des secteurs qui portent un itinéraire, et pas celle
   des temps connus : Staten Island a bien une durée depuis Midtown, mais
   deux heures et demie sur une demi-course à l'heure. Peinte comme les
   autres, elle prenait le rouge du plus lointain et c'est elle qui tenait
   le haut de l'échelle, alors qu'aucun itinéraire ne lui est tracé. Un sol
   coloré doit avoir son trait.

   C'est l'aller qui colore le sol, pas le retour : la question que pose une
   isochrone est « combien de temps pour y aller ». */
function bandOf(s) { return BAND[s]; }

/* La couleur du sol d'un secteur : l'isochrone, en valeur et non en teinte.

   Le sol a d'abord porté la rampe du trafic, vert à rouge, comme les
   itinéraires. C'était illisible : le Queens et Brooklyn sont d'immenses
   surfaces presque vides de tours, et deux aplats orange de cette taille
   écrasaient la maquette entière. La règle que la carte suit depuis le
   début — rien de saturé au-dessus du sol sauf le jaune du taxi — est ce
   qui la rend lisible, et la rampe la violait à elle seule.

   Le temps se lit donc en clarté : le secteur le plus proche s'éclaire,
   le plus lointain s'enfonce dans la nuit. C'est un dégradé séquentiel à
   teinte unique, la forme faite pour une grandeur ordonnée, et il laisse
   la couleur du trafic aux seuls itinéraires, qui sont fins.

   La teinte de secteur reste dessous : on reconnaît toujours Brooklyn de
   Queens, mais c'est leur clarté qui dit lequel est près. */
function groundOf(s) {
  const t = TINT[s] || [60, 60, 60];
  /* Le quartier choisi passe en surbrillance, et celui qu'on survole, sur
     la carte ou le Sankey, un peu plus fort. */
  const on = ZONE && CITY.order[s] === ZONE;
  const over = HOVERZ && CITY.order[s] === HOVERZ;
  if (NIGHT) { return [t[0], t[1], t[2], over ? 130 : on ? 95 : 30]; }
  /* Le jour, la surbrillance fonce : éclaircir éteindrait les flux. */
  const k = over ? 0.62 : on ? 0.78 : 1;
  return LAND.map((v, i) => Math.round((v * 0.75 + t[i] * 0.25) * k)).concat([255]);
}

/* Une voie d'itinéraire : le segment droit entre les deux nœuds.

   Droit, et non courbe ni routier. La courbe se lisait comme un vol
   d'oiseau, et le chemin routier faisait passer la carte pour un GPS qui
   connaîtrait l'itinéraire réel : elle ne connaît que la durée médiane. */
function lanePath(A, B) {
  const out = [];
  for (let k = 0; k < ROUTE_N; k++) {
    const u = k / (ROUTE_N - 1), w = 1 - u;
    out.push([w * A[0] + u * B[0], w * A[1] + u * B[1], ROAD_Z]);
  }
  return out;
}

/* Longueur cumulée d'une voie, corrigée de la latitude. Elle sert à faire
   avancer la voiture à vitesse constante : sans elle, elle accélérait dans
   les virages, où les points sont plus serrés. */
function cumLen(path) {
  const out = [0];
  for (let k = 1; k < path.length; k++) {
    out.push(out[k - 1] + Math.hypot((path[k][0] - path[k - 1][0]) * KLAT,
                                     path[k][1] - path[k - 1][1]));
  }
  return out;
}

/* La voie de chaque liaison, à plat, pour les couches qui dessinent un
   objet par trajet.

   Il n'y en a plus qu'une par liaison. Le retour n'est pas perdu : il se
   lit en désignant l'autre secteur, puisque la carte montre toujours les
   trajets **au départ** de celui qu'on survole. Deux sens dessinés en même
   temps demandaient deux bandes, donc de l'épaisseur, donc une ville
   couverte de barres. */
function lanes() {
  return ROUTES.map(r => r.ab);
}

/* La géométrie. Elle ne dépend que du secteur de départ et du nœud
   d'aéroport retenu — pas du moment dans le pas — donc elle se calcule au
   changement d'état et pas à chaque trame. */
function build() {
  SECNAME = secNames();
  if (!canFocus(FOCUS)) {
    for (let s = 0; s < SECNAME.length; s++) {
      if (canFocus(s)) { FOCUS = s; break; }
    }
  }
  const around = timesAround(SECNAME[FOCUS]);
  const vol = linkVolumes(SECNAME[FOCUS]);
  const dests = SECTORS.concat(AIRS)
    .filter(s => {
      const d = around[SECNAME[s]], t = vol[SECNAME[s]];
      return s !== FOCUS && d && d.ab && d.ba
             && t && t.ab >= 1 && t.ba >= 1;
    });
  LABEL_POS = labelSpots();
  /* La voiture garde sa place sur sa voie d'un pas à l'autre : la remettre
     au tirage à chaque changement de pas faisait sauter les quatorze
     voitures en même temps, une fois par seconde et demie. */
  const was = {};
  for (const r of ROUTES) { was[r.s] = [r.ab.p, r.ab.tp]; }
  const A = nodeAt(FOCUS);
  ROUTES = dests.map(s => {
    const k = was[s] || [Math.random(), Math.random()];
    return {
      s: s, name: SECNAME[s], A: A, B: nodeAt(s),
      /* `p` est la phase du chapelet, `tp` celle de la voiture : elles
         avancent au même rythme mais pas ensemble, sinon la voiture reste
         posée sur un triangle pour toujours. */
      ab: { p: k[0], tp: k[1], min: 0, trips: 0, c: [128, 128, 128],
            name: SECNAME[s], s: s, ix: 0 },
    };
  });
  ROUTES.forEach((r, i) => { r.ab.ix = i; });
  SIG = "";
  refresh(true);
}

/* La géométrie des trajets : un tracé par liaison, sur l'axe.

   Il n'y a plus d'épaisseur à loger, donc plus d'écart de voie : le chemin
   de l'aller est le chemin tout court. */
function shapeLanes() {
  for (const r of ROUTES) {
    const pa = lanePath(r.A, r.B);
    r.ab.path = pa; r.ab.cum = cumLen(pa); r.ab.tie = tiePoint(pa);
    r.ab.at = pillSpot(r.A, r.B, 1);
  }
}

/* Ce qui glisse : les durées, les couleurs, l'isochrone. La géométrie ne
   bouge pas, donc elle n'est pas refaite.

   Les couches ne sont reconstruites que lorsque l'image changerait
   vraiment : une minute entière de plus, ou un cran de couleur sur
   quarante. Les refaire à chaque trame retaillerait quatorze étiquettes
   soixante fois par seconde pour un dessin identique. */
function refresh(force) {
  if (!ROUTES.length) { return; }
  const around = timesAround(SECNAME[FOCUS]);
  let mn = Infinity, mx = 0;
  for (const r of ROUTES) {
    const d = around[r.name];
    if (!d || !d.ab) { continue; }
    if (d.ab.min < mn) { mn = d.ab.min; }
    if (d.ab.min > mx) { mx = d.ab.min; }
  }
  TMIN = isFinite(mn) ? mn : 0;
  TMAX = mx > TMIN ? mx : TMIN + 1;
  BAND = {};
  let sig = SECNAME[FOCUS] + "|";
  for (const r of ROUTES) {
    const d = around[r.name];
    if (!d || !d.ab) { continue; }
    const u = (d.ab.min - TMIN) / (TMAX - TMIN);
    r.ab.min = d.ab.min;
    r.ab.trips = d.ab.trips;
    /* La couleur ne peint plus de bande : elle ne reste que sur le liseré
       de la pastille et sur le fil qui l'attache, pour ranger les durées
       d'un coup d'oeil sans rien étaler sur la ville. */
    r.ab.c = ramp(u);
    sig += Math.round(d.ab.min) + "," + Math.round(u * 40) + ";";
    BAND[r.s] = u;
  }
  if (force) { shapeLanes(); }
  if (!force && sig === SIG) { return; }
  SIG = sig;
  STATIC = staticLayers();
  paintSigns();
  timeKey();
}

/* Changer de secteur de départ au survol. Un clic serait un geste de plus
   pour la même chose, et une carte de temps de trajet se promène : on passe
   sur Brooklyn pour voir ce que Brooklyn voit.

   Sortir de la ville ne remet rien à zéro — la carte garde le dernier
   secteur touché, ce qui est ce qu'on veut en lâchant la souris. */
let HOVERED = null;
function setFocus(s) {
  /* Le survol d'un secteur ne change plus la carte : il fait battre le
     clignotant du Sankey, par le canal commun. */
  const zone = s >= 0 ? secNames()[s] || null : null;
  if (zone !== HOVERED) {
    HOVERED = zone;
    /* Le canal ne renvoie pas à son émetteur : la carte s'allume elle-même. */
    HOVERZ = zone;
    channel.postMessage({ type: "hover", zone });
    onHoverZone();
  }
  return;   // le survol de secteur est retiré : la carte montre toute la ville
  if (!(s >= 0) || s === FOCUS || !canFocus(s)) { return; }
  FOCUS = s;
  build();
}

/* La légende, dans le coin de la carte : un symbole et son nom. Elle est
   posée sur la couleur de la terre, pour que le jaune des flux y soit
   exactement celui de la carte. */
/* Une étiquette en pastille : fond ardoise à 80 %, coins arrondis, lettres
   blanches. deck.gl 8.9 ne sait pas arrondir le fond d'un TextLayer : la
   pastille est donc dessinée dans un canvas, avec la fonte de la page, et
   posée comme une icône. */
/* Le style des noms, à la manière des fonds de carte : petites capitales
   espacées, encre ardoise adoucie, et un halo fin de la couleur de la terre
   qui détache la lettre sans dessiner de contour. */
function nameStyle(px, weight, alpha) {
  return {
    getSize: px, sizeUnits: "pixels",
    fontFamily: "Archivo, Helvetica Neue, Arial, sans-serif", fontWeight: weight,
    fontSettings: { sdf: true, fontSize: 64, buffer: 10 },
    outlineWidth: 1.6,
    outlineColor: NIGHT ? [26, 24, 28, 190] : [176, 176, 194, 200],
    getColor: NIGHT ? [226, 222, 238, alpha] : [46, 42, 66, alpha],
    parameters: { depthTest: false },
  };
}
// Le jour, le bleu-vert des aéroports foncé : LGA se perdait sur la terre.
const AIR_DAY = [24, 96, 110];
const PILLS = {};
function pill(text, px, weight) {
  const key = text + "|" + px + "|" + weight;
  if (PILLS[key]) { return PILLS[key]; }
  const S = 3, padX = px * 0.5, padY = px * 0.28;
  const font = weight + " " + px * S + "px Archivo, 'Helvetica Neue', Arial, sans-serif";
  const cv = document.createElement("canvas"), g = cv.getContext("2d");
  g.font = font;
  const w = Math.ceil(g.measureText(text).width / S + 2 * padX), h = Math.ceil(px + 2 * padY);
  cv.width = w * S; cv.height = h * S;
  g.font = font;
  g.fillStyle = NIGHT ? "rgba(62,58,78,0.7)" : "rgba(70,66,92,0.7)";
  g.beginPath(); g.roundRect(0, 0, w * S, h * S, Math.min(h * S / 2, 5 * S)); g.fill();
  g.fillStyle = "#ffffff"; g.textBaseline = "middle"; g.textAlign = "center";
  g.fillText(text, w * S / 2, h * S / 2 + S * 0.5);
  return (PILLS[key] = { id: key, url: cv.toDataURL(), width: w * S, height: h * S,
                         anchorY: h * S / 2, size: h });
}

/* L'avion sur sa piste : le même dessin dans la légende et sur la carte. */
function airIcon(c, w) {
  const col = "rgb(" + c.join(",") + ")";
  return '<svg width="' + w + '" height="' + Math.round(w * 14 / 16) + '" viewBox="0 0 16 14"'
    + ' xmlns="http://www.w3.org/2000/svg" aria-hidden="true"><g transform="translate(1 0)'
    + ' scale(0.5)"><path transform="rotate(60 12 12)" fill="' + col + '" d="M21 16v-2l-8-5'
    + 'V3.5c0-.83-.67-1.5-1.5-1.5S10 2.67 10 3.5V9l-8 5v2l8-2.5V19l-2 1.5V22l3.5-1 3.5 1'
    + 'v-1.5L13 19v-5.5l8 2.5z"/></g><path d="M0 13H16" stroke="' + col + '"'
    + ' stroke-width="1.4" stroke-linecap="round"/></svg>';
}

function timeKey() {
  const el = document.getElementById("legend");
  if (!el || !CFG.legend) { return; }
  /* Le flux et ce qu'un trait veut dire, rien de plus : les aéroports sont
     nommés sur la carte, la période est en bas de la page. */
  const gold = "rgb(" + F_MID.join(",") + ")";
  const flow = '<svg class="kf" width="26" height="12" viewBox="0 0 26 12" aria-hidden="true">'
    + '<defs><linearGradient id="kft" gradientUnits="userSpaceOnUse" x1="0" x2="11">'
    + '<stop stop-color="' + gold + '" stop-opacity="0"/><stop offset="1" stop-color="'
    + gold + '"/></linearGradient></defs>'
    + [[2.5, 0, 1.6], [6, -0.9, 1.9], [9.5, -0.4, 1.4]].map(q =>
        '<g style="animation-delay:' + q[1] + 's;animation-duration:' + q[2] + 's">'
        + '<path d="M0 ' + q[0] + 'H11" stroke="url(#kft)" stroke-width="1.4"'
        + ' stroke-linecap="round"/></g>').join("") + "</svg>";
  const row = (mark, text) => "<p><u>" + mark + "</u>" + text + "</p>";
  el.className = "key";
  el.style.background = NIGHT ? "rgba(28,26,30,0.6)"
                              : "rgba(" + LAND.join(",") + ",0.6)";
  el.style.color = NIGHT ? "rgb(170,166,182)" : "rgb(70,66,86)";
  el.innerHTML = row(flow, "Flux de taxis entre les zones, en moyenne sur une heure");
  /* Une marge basse au cadrage, sans quoi Harlem sort par le haut. */
  LEGH = 28;
}

/* Où se trouve un point à une fraction donnée d'une voie, et dans quel cap.
   La fraction porte sur la longueur parcourue et non sur le rang du point :
   sans cela le chevron accélérait dans les virages, où les points de la
   courbe sont plus serrés. */
function alongLane(d, f) {
  const total = d.cum[d.cum.length - 1] || 1;
  const want = f * total;
  let j = 1;
  while (j < d.cum.length - 1 && d.cum[j] < want) { j++; }
  const seg = (d.cum[j] - d.cum[j - 1]) || 1;
  const v = (want - d.cum[j - 1]) / seg;
  const a = d.path[j - 1], b = d.path[j];
  return [a[0] + (b[0] - a[0]) * v, a[1] + (b[1] - a[1]) * v,
          Math.atan2(b[1] - a[1], (b[0] - a[0]) * KLAT) * (180 / Math.PI)];
}

/* Le train de chevrons de chaque voie avance d'une fraction par trame, et
   non d'une position calculée sur l'horloge : la durée change d'un pas à
   l'autre, et une position déduite du temps absolu ferait sauter tout le
   train en arrière à chaque changement de pas.

   Le temps mis à parcourir la voie de bout en bout est proportionnel au
   temps de trajet mesuré, étalon commun au bloc. Ce n'est donc pas la
   vitesse de la course qui est montrée — une voie courte franchie en peu
   de temps paraît lente — mais sa durée, qui est la donnée. La densité des
   chevrons, elle, est la même partout, pour que seule la vitesse parle.

   Les chevrons prennent la couleur de leur voie, assombrie : posés dessus
   en clair ils se seraient confondus avec elle, et en blanc ils auraient
   été la chose la plus voyante de la carte. */
function arrowsAdvance(dt) {
  const all = lanes();
  if (!all.length) { RIDE = null; return; }
  let n = 0;
  /* Le pas est le même partout : la densité du chapelet ne dit rien, seule
     sa vitesse parle, et elle est la durée. */
  const step = ARROW_BOX * ARROW_RUN * ARROW_GAP * ARROW_DEG;
  for (const d of all) {
    d.arr = Math.max(3, Math.round((d.cum[d.cum.length - 1] || 0) / step));
    n += d.arr + 1;
  }
  /* Des objets et non des tableaux binaires : la couche des chevrons porte
     une couleur par chevron, et deck.gl ne rendait rien du tout quand elle
     lui était passée en attribut binaire. Cent trente-six objets refaits
     par trame ne coûtent rien à côté. */
  const items = [], cars = [];
  for (const d of all) {
    const ms = Math.max(2600, d.min * MIN_MS);
    d.p += dt / ms;
    while (d.p >= 1) { d.p -= 1; }
    d.tp += dt / ms;
    while (d.tp >= 1) { d.tp -= 1; }
    for (let k = 0; k < d.arr; k++) {
      let f = d.p + k / d.arr;
      f -= Math.floor(f);
      const q = alongLane(d, f);
      items.push({ p: [q[0], q[1], ROAD_Z + 14], a: q[2], c: ARROW_RGB,
                   s: ARROW_BOX, i: "arrow" });
    }
    for (let k = 0; k < CARS_PER; k++) {
      /* Chaque voiture a sa phase propre, tirée une fois pour toutes : sept
         voitures reparties du même point au même instant se suivaient en
         rang d'oignons, et leurs sept étiquettes avec. */
      let u = d.tp - k * CARS_GAP;
      u -= Math.floor(u);
      const t = alongLane(d, CARS_FROM + (1 - CARS_FROM) * u);
      cars.push({ p: [t[0], t[1], ROAD_Z + 26], a: t[2], d: d,
                  lead: k === 0 });
    }
  }
  RIDE = { n: n, items: items, cars: cars,
           leads: cars.filter(c => c.lead) };
}
/* Les étiquettes sont ramenées dans le cadre en pixels, pas en degrés : la
   vue est tournée de 29 degrés, si bien qu'une borne en longitude ne
   correspond à aucun bord de l'écran et le nom de Brooklyn sortait quand
   même. On projette, on borne, on reprojette. */
function clampedTo(g, z, padX, padTop, padBot) {
  const el = document.getElementById("city");
  const W = el.clientWidth || 600, H = el.clientHeight || 400;
  if (!VIEWSTATE || !deck.WebMercatorViewport) { return g; }
  const vp = new deck.WebMercatorViewport(
    Object.assign({ width: W, height: H }, VIEWSTATE));
  /* Le repère est posé en altitude : sa place à l'écran n'est pas celle du
     sol sous lui. On borne la position affichée, puis on retire ce décalage
     pour retrouver le point de sol à donner à la couche. */
  const p0 = vp.project([g[0], g[1], 0]);
  const p1 = vp.project([g[0], g[1], z]);
  const x = Math.min(W - padX, Math.max(padX, p1[0]));
  const y = Math.min(padBot, Math.max(padTop, p1[1]));
  return vp.unproject([x - (p1[0] - p0[0]), y - (p1[1] - p0[1])]);
}

function labelSpots() {
  const el = document.getElementById("city");
  const W = el.clientWidth || 600, H = el.clientHeight || 400;
  if (!VIEWSTATE || !deck.WebMercatorViewport) {
    return SECTORS.map(a => CITY.lonlat[a]);
  }
  const padX = Math.min(64, W * 0.14), padY = Math.min(28, H * 0.07);
  return SECTORS.map(
    a => clampedTo(CITY.lonlat[a], ALT + 340, padX, padY, H - padY));
}

/* La pastille des minutes, posée à côté de sa voie et ramenée dans le
   cadre.

   À côté et non au bout : au bout, les deux sens se superposaient au même
   endroit et il fallait savoir lequel était au-dessus. Chacune se range
   maintenant de son côté du trait, à deux tiers du trajet — assez loin du
   départ pour que les sept liaisons ne s'empilent pas sur Midtown, assez
   loin de l'arrivée pour ne pas mordre sur le nom du secteur.

   Brooklyn et les aéroports ont leur centre hors champ : leur pastille
   tombait sous le bord inférieur, et deux trajets sur sept n'affichaient
   plus leur durée. Le tracé, lui, garde son vrai bout et sort du cadre —
   une route qui quitte l'écran est juste, une durée invisible ne l'est pas.

   Le bas réserve la hauteur de la clé : une pastille posée dessus la
   rendait illisible. */
/* Le point de la voie que la pastille décrit. Le fil part de là. */
function tiePoint(path) {
  const c = cumLen(path), L = c[c.length - 1] || 1e-9;
  const want = L * PILL_AT;
  let j = 1;
  while (j < c.length - 1 && c[j] < want) { j++; }
  const v = (want - c[j - 1]) / ((c[j] - c[j - 1]) || 1e-9);
  const a = path[j - 1], b = path[j];
  return [a[0] + (b[0] - a[0]) * v, a[1] + (b[1] - a[1]) * v];
}

function pillSpot(A, B, side) {
  const dx = (B[0] - A[0]) * KLAT, dy = B[1] - A[1];
  const len = Math.hypot(dx, dy) || 1e-6;
  const px = -dy / len / KLAT, py = dx / len;
  const off = side * Math.max(0.006, len * PILL_OFF);
  const g = [A[0] + (B[0] - A[0]) * PILL_AT + px * off,
             A[1] + (B[1] - A[1]) * PILL_AT + py * off];
  const el = document.getElementById("city");
  const W = el.clientWidth || 600, H = el.clientHeight || 400;
  const padX = Math.min(52, W * 0.09);
  return clampedTo(g, ROAD_Z + 54, padX, HEAD + 16, H - LEGH - 20);
}

/* La pastille d'une liaison : d'où l'on part, où l'on va, et combien de
   minutes. Une seule par trajet, maintenant qu'il n'y a qu'un sens.

   Le nom du départ est répété sur chaque pastille alors qu'il est le même
   partout. C'est voulu : la pastille se lit seule, sans remonter au titre
   du bloc, et c'est le seul endroit où le sens du trajet est écrit en
   toutes lettres.

   Le liseré reprend la couleur de la durée, ce qui range les sept
   pastilles entre elles sans rien peindre sur la ville. */
/* Les pancartes.

   Une par liaison, posée sur le toit du taxi et portée par le DOM : elles
   sont reprojetées à chaque trame à partir de la position de la voiture,
   comme le ferait une annotation de carte. Le texte dit la destination et
   la durée ; le départ est dans le titre du bloc, et le répéter sept fois
   faisait sept fois « Midtown ».

   Le décalage vertical suit la taille du taxi : la pointe de la queue
   tombe sur son pavillon. */
let SIGNS = {};

function signHost() { return document.getElementById("signs"); }

function paintSigns() {
  const host = signHost();
  if (!host) { return; }
  if (!NIGHT) { host.className = "day"; }
  const want = {};
  for (const r of ROUTES) { want[r.s] = r; }
  for (const k of Object.keys(SIGNS)) {
    if (!want[k]) { SIGNS[k].el.remove(); delete SIGNS[k]; }
  }
  for (const r of ROUTES) {
    let sg = SIGNS[r.s];
    if (!sg) {
      const el = document.createElement("div");
      el.className = "sign";
      el.innerHTML = '<div class="card"><span class="from"></span>'
                   + '<span class="to"></span><span class="min"></span>'
                   + '</div><i class="wire"></i><i class="dot"></i>';
      host.appendChild(el);
      sg = SIGNS[r.s] = { el: el, from: el.querySelector(".from"),
                          to: el.querySelector(".to"),
                          min: el.querySelector(".min"), txt: "", col: "" };
    }
    /* La clé porte le départ : en changeant de secteur de survol, une
       étiquette gardée telle quelle aurait affiché l'ancien départ. */
    const key = SECNAME[FOCUS] + " > " + r.name;
    if (sg.txt !== key) {
      sg.from.innerHTML = SECNAME[FOCUS] + " <i>vers</i>";
      sg.to.textContent = r.name;
      sg.txt = key;
    }
    const c = r.ab.c;
    const col = "rgb(" + c[0] + "," + c[1] + "," + c[2] + ")";
    if (sg.col !== col) { sg.el.style.color = col; sg.col = col; }
    /* Au dixième de minute : c'est la précision de la médiane calculée,
       et arrondir à l'unité effaçait l'écart entre deux liaisons proches. */
    const m = Math.round(r.ab.min * 10) / 10;
    if (sg.m !== m) {
      sg.min.innerHTML = m.toFixed(1) + '<b>min</b>';
      sg.m = m;
    }
  }
}

/* Reprojeter, et cacher ce qui sort du cadre : une pancarte laissée au
   bord se collait contre le liseré du bloc. */
function placeSigns() {
  const host = signHost(), el = document.getElementById("city");
  if (!host || !el || !RIDE || !VIEWSTATE || !deck.WebMercatorViewport) {
    return;
  }
  const W = el.clientWidth || 600, H = el.clientHeight || 400;
  const vp = new deck.WebMercatorViewport(
    Object.assign({ width: W, height: H }, VIEWSTATE));
  for (const c of RIDE.leads) {
    const g = SIGNS[c.d.s];
    if (!g) { continue; }
    const q = vp.project([c.p[0], c.p[1], c.p[2]]);
    const out = q[0] < 24 || q[0] > W - 24 || q[1] < 30 || q[1] > H - LEGH;
    g.el.style.display = out ? "none" : "block";
    if (out) { continue; }
    g.el.style.left = Math.round(q[0]) + "px";
    g.el.style.top = Math.round(q[1] - 3) + "px";
  }
}

/* Un aéroport se choisit comme un quartier : clic sur son pictogramme ou
   son sigle, second clic pour revenir à la ville entière. */
const AIR_PICK = {
  pickable: true,
  onHover: info => setFocus(info && info.object ? info.object.s : -1),
  onClick: info => {
    const z = info && info.object && info.object.area;
    if (z) { setZone(z === ZONE ? null : z); }
  },
};
function staticLayers() {
  const out = [];
  out.push(new deck.PolygonLayer({
    id: "ground", data: CITY.polys, extruded: false, filled: true,
    stroked: false, pickable: true,
    /* C'est le sol qui reçoit le survol, et non les tours : les tours ne
       sont pas pickable, donc le pointeur traverse la ville et touche la
       zone qui est dessous. */
    onHover: info => setFocus(info && info.object ? info.object.s : -1),
    /* Un clic choisit le quartier pour tout le dashboard ; un second clic
       sur le même revient à la ville entière. */
    onClick: info => {
      const z = info && info.object ? CITY.order[info.object.s] : null;
      if (z) { setZone(z === ZONE ? null : z); }
    },
    getPolygon: d => d.p,
    getFillColor: d => groundOf(d.s),
    /* Le sol est la seule couche dont les données ne changent pas d'un pas
       à l'autre — ce sont les mêmes polygones. deck.gl ne relit donc pas
       ses couleurs tout seul : sans ce déclencheur, l'isochrone restait
       celle du premier pas et du premier secteur de départ. */
    updateTriggers: { getFillColor: [SIG, ZONE, HOVERZ] },
  }));
  /* Le contour du secteur de départ, par-dessus les tours : le sol teinté
     seul se perdait sous les bâtiments de Manhattan, et l'on ne voyait pas
     d'où partaient les trajets. */
  out.push(new deck.PolygonLayer({
    id: "focus-edge", data: CITY.polys.filter(d => d.s === FOCUS),
    filled: false, stroked: true, pickable: false,
    getPolygon: d => d.p, lineWidthUnits: "pixels", getLineWidth: 2.4,
    getLineColor: rgb(C.accent).concat([235]),
    parameters: { depthTest: false },
  }));
  out.push(new deck.PolygonLayer({
    id: "buildings", data: CITY.bld, extruded: true, filled: true,
    pickable: false,
    getPolygon: d => d.p,
    getElevation: d => d.h * EXAG,
    getFillColor: d => {
      const g = GROUND[d.s], t = Math.min(1, (d.h - 61) / 240);
      const k = LIFT_K[0] + LIFT_K[1] * t;
      /* Les façades laissent passer un peu du sol : la ville se pose
         sur la carte au lieu de la masquer, et un itinéraire qui passe
         derrière une tour ne disparaît pas tout à fait. Un peu, et pas
         plus : à 212 les tours de nuit perdaient leur éclat, le sol
         sombre traversant les façades claires. */
      return [g[0] + (LIFT[0] - g[0]) * k, g[1] + (LIFT[1] - g[1]) * k,
              g[2] + (LIFT[2] - g[2]) * k, 238];
    },
    /* L'ambiante et la rasante additionnées dépassaient 1 : les toits
       saturaient en blanc quelle que soit leur couleur de base. */
    material: { ambient: 0.70, diffuse: 0.62, shininess: 10,
                specularColor: [30, 28, 38] },
  }));
  /* Les arrivées : un petit disque clair, d'une autre couleur que le
     départ, posé au centre de chaque secteur atteint. Sans eux, les sept
     chapelets se terminaient dans le vide. */
  out.push(new deck.ScatterplotLayer({
    id: "dests", data: ROUTES, pickable: false,
    getPosition: d => [d.B[0], d.B[1], ROAD_Z + 16],
    radiusUnits: "pixels", getRadius: 4.2,
    stroked: true, filled: true, lineWidthUnits: "pixels",
    getLineWidth: 1.8,
    getFillColor: NIGHT ? [238, 235, 228, 240] : [46, 44, 58, 240],
    getLineColor: [SCENE_BG[0], SCENE_BG[1], SCENE_BG[2], 232],
    parameters: { depthTest: false },
  }));
  /* Le point de départ, à la manière d'un GPS : un disque, son anneau, et
     une auréole large et faible qui le fait repérer de loin sans
     l'épaissir. Il prend le jaune du taxi, qui est la couleur de ce qui
     nous concerne. */
  out.push(new deck.ScatterplotLayer({
    id: "focus-halo", data: [nodeAt(FOCUS)], pickable: false,
    getPosition: d => [d[0], d[1], ROAD_Z + 14],
    radiusUnits: "pixels", getRadius: 15,
    stroked: true, filled: true, lineWidthUnits: "pixels",
    getLineWidth: 1.2,
    getFillColor: rgb(C.accent).concat([28]),
    getLineColor: rgb(C.accent).concat([96]),
    parameters: { depthTest: false },
  }));
  out.push(new deck.ScatterplotLayer({
    id: "focus", data: [nodeAt(FOCUS)], pickable: false,
    getPosition: d => [d[0], d[1], ROAD_Z + 18],
    radiusUnits: "pixels", getRadius: 8.4,
    stroked: true, filled: true, lineWidthUnits: "pixels",
    getLineWidth: 3.4,
    getFillColor: rgb(C.accent).concat([255]),
    getLineColor: [SCENE_BG[0], SCENE_BG[1], SCENE_BG[2], 238],
    parameters: { depthTest: false },
  }));
  /* La pastille des minutes, posée à l'arrivée. C'est le seul nombre écrit
     sur la carte, et il est écrit là où l'on arrive : le temps de trajet
     est une propriété de la destination, pas du tracé. Le liseré de la
     pastille reprend la couleur de son itinéraire, ce qui rattache le
     nombre à son trait quand deux pastilles se touchent. */

  /* Sans depthTest coupé, les tours mangeaient la première lettre : le texte
     passait derrière une façade plus haute que son altitude. */
  out.push(new deck.TextLayer({
    id: "zone-text", data: SECTORS, pickable: false,
    getPosition: a => {
      const p = LABEL_POS[a] || CITY.lonlat[a];
      return [p[0], p[1], ALT + LABEL_LIFT];
    },
    getText: a => SPACED[a], ...nameStyle(9.5, 600, 205),
  }));
  if (AIRPORTS.length) {
    out.push(new deck.ScatterplotLayer({
      /* Un aéroport n'est pas un secteur de plus : c'est la seule
         destination qui ne touche pas les autres et la plus lointaine en
         temps. Son repère est donc plus grand qu'un centre de secteur, et
         plein, pour qu'on le trouve avant de lire les trois lettres. */
      id: "air-ring", data: AIRPORTS, pickable: true,
      onHover: info => { if (info && info.object) { setFocus(info.object.s); } },
      getPosition: d => [d.lon, d.lat, ALT + 160],
      radiusUnits: "pixels", getRadius: d => (d.s === FOCUS ? 10 : 7.6),
      stroked: true, filled: true, lineWidthUnits: "pixels",
      getFillColor: [SCENE_BG[0], SCENE_BG[1], SCENE_BG[2], 210],
      getLineWidth: d => (d.s === FOCUS ? 3.4 : 2),
      getLineColor: d => (d.s === FOCUS ? rgb(C.accent).concat([255])
                                        : d.rgb.concat([225])),
      updateTriggers: { getRadius: [FOCUS], getLineWidth: [FOCUS],
                        getLineColor: [FOCUS] },
      parameters: { depthTest: false },
    }));
    /* L'avion sur sa piste, au-dessus du sigle. */
    out.push(new deck.IconLayer({
      id: "air-icon", data: AIRPORTS, ...AIR_PICK,
      getPosition: d => [d.lon, d.lat, ALT + LABEL_LIFT],
      getIcon: d => ({ id: d.code, width: 64, height: 56, anchorY: 28,
        url: "data:image/svg+xml;charset=utf-8," + encodeURIComponent(
          airIcon(NIGHT ? d.rgb : AIR_DAY, 64)) }),
      getSize: 14, sizeUnits: "pixels", getPixelOffset: [0, -13],
      parameters: { depthTest: false },
    }));
    /* Newark et Staten Island reçoivent des courses sans être des secteurs
       de la carte : sans nom, leurs traits filaient vers une terre muette. */
    const far = (CITY.order || []).map((n, k) => ({ n, p: CITY.lonlat[k] }))
      .filter(d => d.p && (d.n === "Staten Island" || d.n === "EWR")
                   && FARSEEN.includes(d.n));
    const ewr = far.filter(d => d.n === "EWR" && EWR_AT).map(d => ({ code: "EWR",
      lon: EWR_AT[0], lat: EWR_AT[1], rgb: AIRPORTS[0].rgb }));
    const siText = "STATEN ISLAND".split("").join(" ");
    out.push(new deck.TextLayer({
      id: "far-text", data: far.filter(d => d.n !== "EWR"), pickable: false,
      getPosition: () => [SI_AT[0], SI_AT[1], ROAD_Z + 30],
      getText: () => siText, ...nameStyle(8.5, 600, 190),
    }));
    /* Les îles portent le nom de leur zone, en petit et au sol : elles
       reçoivent des courses, et sans nom on ne savait pas où filaient les
       traits. */
    const seen = {};
    const isles = META.zones.filter(z => /Island|Jamaica Bay|Broad Channel/.test(z.name)
        && z.borough !== "Staten Island"
        // Roosevelt et Randalls sont sous les flux de Manhattan : illisibles.
        && !/Long Island City|Coney Island|Roosevelt|Randalls/.test(z.name))
      .map(z => ({ n: z.name.replace(/\/.*$/, "").replace("Governor's", "Governors"),
                   p: [z.lon, z.lat] }))
      .filter(z => !seen[z.n] && (seen[z.n] = 1));
    /* Sans course, ces trois-là ne sont pas dans les zones servies ; on les
       nomme quand même, ce sont les îles qu'on voit au pied de Downtown. */
    for (const [n, lon, lat] of [["Governors Island", -74.0165, 40.6895],
                                 ["Liberty Island", -74.0445, 40.6892],
                                 ["Ellis Island", -74.0396, 40.6990]]) {
      if (!seen[n]) { seen[n] = 1; isles.push({ n, p: [lon, lat] }); }
    }
    out.push(new deck.TextLayer({
      // Sur une carte basse, ces petits noms se marchaient dessus avec Downtown.
      // shortcut: les petites îles (Ellis, Liberty, Governors, City Island)
      // restaient illisibles à 7 px ; seules Staten Island et EWR sont nommées.
      id: "isle-text", data: [],
      pickable: false,
      getPosition: d => [d.p[0], d.p[1], ROAD_Z + 30],
      getText: d => d.n, ...nameStyle(7, 500, 170),
      // Posés sur l'eau ou au bord : le halo prend la couleur de la page.
      outlineColor: NIGHT ? [18, 16, 14, 200] : [247, 245, 242, 220],
    }));
    out.push(new deck.IconLayer({
      id: "far-icon", data: ewr, pickable: false,
      getPosition: d => [d.lon, d.lat, ROAD_Z + 30],
      getIcon: d => ({ id: d.code, width: 64, height: 56, anchorY: 28,
        url: "data:image/svg+xml;charset=utf-8," + encodeURIComponent(
          airIcon(NIGHT ? d.rgb : AIR_DAY, 64)) }),
      getSize: 14, sizeUnits: "pixels", getPixelOffset: [0, -13],
      parameters: { depthTest: false },
    }));
    out.push(new deck.TextLayer({
      id: "far-air", data: ewr, pickable: false,
      getPosition: d => [d.lon, d.lat, ROAD_Z + 30],
      getText: d => d.code, getSize: 10.5, sizeUnits: "pixels",
      fontFamily: "Archivo, Helvetica Neue, Arial, sans-serif", fontWeight: 700,
      fontSettings: { sdf: true, fontSize: 64, buffer: 10 }, outlineWidth: 0,
      outlineColor: NIGHT ? [26, 24, 28, 190] : [176, 176, 194, 200],
      outlineWidth: 1.6,
      getColor: d => (NIGHT ? d.rgb : AIR_DAY).concat([250]),
      parameters: { depthTest: false },
    }));
    out.push(new deck.TextLayer({
      id: "air-text", data: AIRPORTS, ...AIR_PICK,
      getPosition: d => [d.lon, d.lat, ALT + LABEL_LIFT],
      getText: d => d.code, getSize: 10.5, sizeUnits: "pixels",
      fontFamily: "Archivo, Helvetica Neue, Arial, sans-serif",
      fontWeight: 700,
      fontSettings: { sdf: true, fontSize: 64, buffer: 10 },
      outlineWidth: 0, outlineColor: NIGHT ? [26, 24, 28, 190] : [176, 176, 194, 200],
      outlineWidth: 1.6,
      getColor: d => (NIGHT ? d.rgb : AIR_DAY).concat([250]),
      parameters: { depthTest: false },
    }));
  }
  return out;
}

let ZC = {}, OD = [], ODIR = [], VMAX = 1, DIR = [], DMAX = 1, PARTS = [], LOOP = 60, TRIPLAYER = null, FLOWMODE = "amber", FLOWLAYER = null, FLOWKEY = "";
const F_DEP = [79, 195, 247], F_ARR = [255, 173, 66], F_ONE = [255, 196, 92];
const F_DUR = [[4, [255, 244, 170]], [12, [255, 173, 66]], [25, [236, 84, 92]],
               [45, [176, 62, 196]], [70, [110, 70, 220]]];
function durRgb(m) {
  if (m <= F_DUR[0][0]) { return F_DUR[0][1]; }
  for (let i = 1; i < F_DUR.length; i++) {
    if (m <= F_DUR[i][0]) {
      const [a, ca] = F_DUR[i - 1], [b, cb] = F_DUR[i], t = (m - a) / (b - a);
      return ca.map((c, k) => Math.round(c + (cb[k] - c) * t));
    }
  }
  return F_DUR[F_DUR.length - 1][1];
}
/* Toutes les courses, en traits droits posés sur la ville. La lumière
   s'additionne : là où beaucoup de trajets se superposent, la carte
   s'éclaire. Les trajets qui partent du secteur survolé gardent leur pleine
   lumière ; les autres restent en fond, au tiers. */
/* Le champ de courants, dans les deux sens.

   Un champ unique additionne les directions : l'aller et le retour
   s'annulent, et JFK (198 départs/h, 40 arrivées/h) ne coulait que vers
   Manhattan. Ici chaque case garde huit champs, un par cap (tranches de
   45°). Un trajet ne pousse que le champ de son cap ; deux flux opposés
   restent donc séparés. Chaque particule choisit un cap à sa naissance et
   le suit. Elle roule à droite de son axe, comme une voiture : l'aller et le
   retour coulent côte à côte au lieu de se superposer.

   La couleur est celle du quartier de départ dominant dans la case et le
   cap : d'où viennent les taxis qui passent là. */
const FB = { w: -74.06, s: 40.56, e: -73.70, n: 40.93 };
const FD_LAT = 0.0025, FD_LON = FD_LAT / Math.cos(40.73 * Math.PI / 180);
const F_BINS = 8, F_LANE = 0.0011;          // ~120 m à droite de l'axe
let FGW = 0, FGH = 0, FVX = null, FVY = null, FM = null, FMAX = 1, FCUM = null, FACC = 0;
let FPARTS = [], FTICK = 0, DENS = null, FSEC = null, FSECN = [], FSECRGB = [];
/* Trois dosages : nombre de lignes, longueur de traîne, épaisseur et
   intensité. Le jaune seul ; la lumière s'additionne là où le flux est dense. */
const DOSES = {
  leger: { n: 1800, trail: 7, w: 0.6, a: 0.55 },
  moyen: { n: 3600, trail: 9, w: 0.8, a: 0.8 },
  doux: { n: 2700, trail: 8, w: 0.7, a: 0.5 },
  dense: { n: 6500, trail: 12, w: 1.0, a: 1.0 },
};
/* Un trait vaut F_PER courses par heure, en moyenne sur la période : le
   nombre de traits est le total des courses/h affichées divisé par F_PER
   (buildField). La légende le dit ; ne pas changer l'un sans l'autre. */
const F_PER = 1;
let DOSE = "doux", F_N = DOSES.doux.n, F_TRAIL = DOSES.doux.trail;
function setDose(k) {
  DOSE = k; F_TRAIL = DOSES[k].trail;
  if (!FCUM) { return; }
  while (FPARTS.length > F_N) { FPARTS.pop(); }
  while (FPARTS.length < F_N) { const p = {}; fspawn(p); p.age = Math.random() * p.life; FPARTS.push(p); }
}

function buildField() {
  FGW = Math.ceil((FB.e - FB.w) / FD_LON); FGH = Math.ceil((FB.n - FB.s) / FD_LAT);
  const C1 = FGW * FGH, NB = F_BINS;
  FSECN = secNames(); FODC = null;
  const NS = FSECN.length, sidx = {};
  FSECN.forEach((n, k) => { sidx[n] = k; });
  FSECRGB = FSECN.map(n => rgb((META.areaColors || {})[n] || C.dim));
  let vx = [], vy = [], m = [];
  for (let b = 0; b < NB; b++) { vx.push(new Float32Array(C1)); vy.push(new Float32Array(C1)); m.push(new Float32Array(C1)); }
  FSEC = new Float32Array(C1 * NB * NS);
  const DW = FGW * 2, DH = FGH * 2, dg = new Float32Array(DW * DH);
  for (const f of DIR) {
    const a = ZC[f[0]], b = ZC[f[1]], v = f[2];
    const dx = (b[0] - a[0]) / FD_LON, dy = (b[1] - a[1]) / FD_LAT, L = Math.hypot(dx, dy);
    if (L < 0.5) { continue; }
    const ux = dx / L, uy = dy / L, n = Math.ceil(L * 2);
    const bin = ((Math.round(Math.atan2(uy, ux) / (2 * Math.PI / NB)) % NB) + NB) % NB;
    const sk = sidx[a[2]];
    for (let k = 0; k <= n; k++) {
      const lon = a[0] + (b[0] - a[0]) * k / n, lat = a[1] + (b[1] - a[1]) * k / n;
      const i = Math.floor((lon - FB.w) / FD_LON), j = Math.floor((lat - FB.s) / FD_LAT);
      if (i >= 0 && j >= 0 && i < FGW && j < FGH) {
        // Chaque trajet pèse ses courses/h, réparties le long du trait, pas sa longueur.
        const q = j * FGW + i, w = v / (n + 1);
        vx[bin][q] += ux * w; vy[bin][q] += uy * w; m[bin][q] += w;
        if (sk !== undefined) { FSEC[(q * NB + bin) * NS + sk] += w; }
      }
      const di = Math.floor((lon - FB.w) / FD_LON * 2), dj = Math.floor((lat - FB.s) / FD_LAT * 2);
      if (di >= 0 && dj >= 0 && di < DW && dj < DH) { dg[dj * DW + di] += v; }
    }
  }
  const blur = arr => {
    const o = new Float32Array(arr.length);
    for (let j = 0; j < FGH; j++) {
      for (let i = 0; i < FGW; i++) {
        let t = 0, c = 0;
        for (let bj = -1; bj <= 1; bj++) {
          for (let bi = -1; bi <= 1; bi++) {
            const x = i + bi, y = j + bj;
            if (x >= 0 && y >= 0 && x < FGW && y < FGH) { t += arr[y * FGW + x]; c++; }
          }
        }
        o[j * FGW + i] = t / c;
      }
    }
    return o;
  };
  for (let b = 0; b < NB; b++) {
    for (let r = 0; r < 2; r++) { vx[b] = blur(vx[b]); vy[b] = blur(vy[b]); m[b] = blur(m[b]); }
  }
  FVX = vx; FVY = vy; FM = m;
  FMAX = 0;
  for (let b = 0; b < NB; b++) { for (const x of m[b]) { if (x > FMAX) { FMAX = x; } } }
  // Naissances au prorata du volume de chaque couple case × cap.
  FCUM = new Float32Array(C1 * NB); FACC = 0;
  for (let q = 0; q < C1; q++) {
    // Naissances proportionnelles aux courses : sans écrasement, un trait vaut
    // partout le même nombre de courses.
    for (let b = 0; b < NB; b++) { FACC += m[b][q]; FCUM[q * NB + b] = FACC; }
  }
  F_N = Math.max(1, Math.round(DIR.reduce((t, f) => t + f[2], 0) / F_PER));
  for (let k = 0; k < F_N; k++) { const p = {}; fspawn(p); p.age = Math.random() * p.life; FPARTS.push(p); }

  let dmax = 0; for (const x of dg) { if (x > dmax) { dmax = x; } }
  const cv = document.createElement("canvas"); cv.width = DW; cv.height = DH;
  const g = cv.getContext("2d"), img = g.createImageData(DW, DH), lm = Math.log(1 + dmax * 3);
  for (let j = 0; j < DH; j++) {
    for (let i = 0; i < DW; i++) {
      const v = dg[j * DW + i]; if (!v) { continue; }
      const t = Math.log(1 + v * 3) / lm, o = ((DH - 1 - j) * DW + i) * 4;
      img.data[o] = 120 + 135 * t; img.data[o + 1] = 60 + 120 * t; img.data[o + 2] = 20 + 40 * t;
      img.data[o + 3] = Math.round(190 * t);
    }
  }
  g.putImageData(img, 0, 0);
  DENS = cv;
}

/* Un trait est une course : il part de sa zone de départ, file en ligne
   droite et s'éteint à sa zone d'arrivée. La course est tirée au prorata de
   ses courses/h ; le champ ne sert plus qu'à l'éclat et à la couleur. */
let FODC = null, FODT = 0;
const F_STEP = 0.0009;                      // degrés de latitude par image
function fspawn(p) {
  if (!FODC) {
    FODC = new Float32Array(DIR.length); FODT = 0;
    DIR.forEach((f, k) => { FODT += f[2]; FODC[k] = FODT; });
  }
  const r = Math.random() * FODT;
  let lo = 0, hi = FODC.length - 1;
  while (lo < hi) { const mid = (lo + hi) >> 1; if (FODC[mid] < r) { lo = mid + 1; } else { hi = mid; } }
  const f = DIR[lo], a = ZC[f[0]], b = ZC[f[1]];
  // Un peu de jeu autour des centres : sans lui, toutes les courses d'une
  // zone partiraient du même point.
  const jit = () => (Math.random() - 0.5) * 0.004;
  p.x0 = a[0] + jit() * FD_LON / FD_LAT; p.y0 = a[1] + jit();
  const ex = b[0] + jit() * FD_LON / FD_LAT, ey = b[1] + jit();
  const dx = (ex - p.x0) / FD_LON * FD_LAT, dy = ey - p.y0, L = Math.hypot(dx, dy) || 1e-6;
  p.ux = dx / L; p.uy = dy / L;
  p.b = ((Math.round(Math.atan2(p.uy, p.ux) / (2 * Math.PI / F_BINS)) % F_BINS) + F_BINS) % F_BINS;
  p.trail = []; p.age = 0; p.life = Math.max(4, L / F_STEP); p.t = 0; p.c = null;
}

function fadvance() {
  const NS = FSECN.length;
  for (const p of FPARTS) {
    if (p.age > p.life) { fspawn(p); }
    const d = p.age * F_STEP;
    const x = p.x0 + p.ux * d * FD_LON / FD_LAT, y = p.y0 + p.uy * d;
    // Tracé décalé à droite du sens de marche : les deux sens côte à côte.
    p.trail.push([x + p.uy * F_LANE * FD_LON / FD_LAT, y - p.ux * F_LANE, ROAD_Z + 8]);
    if (p.trail.length > F_TRAIL) { p.trail.shift(); }
    const i = Math.floor((x - FB.w) / FD_LON), j = Math.floor((y - FB.s) / FD_LAT);
    if (i >= 0 && j >= 0 && i < FGW && j < FGH) {
      const q = j * FGW + i, m = FM[p.b][q];
      p.t = Math.log(1 + m) / Math.log(1 + FMAX);
      let best = -1, bv = 0;
      for (let k = 0; k < NS; k++) { const w = FSEC[(q * F_BINS + p.b) * NS + k]; if (w > bv) { bv = w; best = k; } }
      p.c = best >= 0 ? FSECRGB[best] : [150, 150, 150];
    }
    p.age++;
  }
}

/* Le jour, un jaune adouci : le jaune taxi plein criait sur la page claire. */
/* Plus de courses = plus de contraste avec le fond : la nuit l'ambre
   s'éclaircit, le jour il fonce vers l'ocre. Un seul sens par thème. */
const F_LOW = NIGHT ? [118, 78, 22] : [236, 206, 120];
const F_MID = NIGHT ? [236, 158, 24] : [212, 158, 16];
const F_HIGH = NIGHT ? [255, 214, 140] : [140, 92, 0];
/* Sans l'addition des lumières de la nuit, le trait de jour est plus opaque. */
const F_ALPHA = NIGHT ? 1 : 1.4;
function fAmber(t) {
  const [a, b, u] = t < 0.6 ? [F_LOW, F_MID, t / 0.6] : [F_MID, F_HIGH, (t - 0.6) / 0.4];
  return a.map((x, k) => Math.round(x + (b[k] - x) * u));
}
/* Couleur du cap : est ambre, nord cyan, ouest rose, sud vert ; la
   luminosité suit le volume. Vers Manhattan depuis le Queens = rose. */
const F_CAP = [[255, 170, 60], [90, 200, 255], [255, 105, 170], [140, 230, 140]];
function fCap(h, t) {
  const x = ((h / (Math.PI / 2)) % 4 + 4) % 4, k = Math.floor(x), u = x - k;
  const a = F_CAP[k], b = F_CAP[(k + 1) % 4], k2 = 0.35 + 0.65 * t;
  return a.map((c, n) => Math.round((c + (b[n] - c) * u) * k2));
}

function flowLayer() {
  if (FLOWMODE !== FLOWKEY) { FLOWKEY = FLOWMODE; flowKey(); }
  /* Construit au premier dessin : les aéroports (AIRNODE) sont alors connus. */
  if (!FSEC && DIR.length && AIRNODE) { buildField(); flowKey(); }
  if (!FPARTS.length) { return []; }
  fadvance(); FTICK++;
  const CT = 1000;
  const out = [];
  if (FLOWMODE === "dens" && DENS) {
    out.push(new deck.BitmapLayer({
      id: "flow-dens", image: DENS, bounds: [FB.w, FB.s, FB.e, FB.n],
      parameters: { depthTest: false },
    }));
  }
  out.push(new deck.TripsLayer({
    id: "flow-currents", pickable: false,
    data: FPARTS.filter(p => p.trail.length > 1),
    getPath: p => p.trail,
    getTimestamps: p => p.trail.map((_, k) => CT - (p.trail.length - 1 - k)),
    /* Un trait naît et s'éteint en fondu, à sa zone de départ et d'arrivée. */
    getColor: p => fAmber(p.t).concat([Math.round(255 * F_ALPHA * DOSES[DOSE].a * (NIGHT ? 1 : 1.7) * (0.35 + 0.65 * p.t)
      * Math.min(1, p.age / 8, (p.life - p.age) / 20))]),
    getWidth: p => DOSES[DOSE].w * (NIGHT ? 1 : 1.3) * (1 + 1.6 * p.t), widthUnits: "pixels", widthMinPixels: 0.8,
    capRounded: true, jointRounded: true, fadeTrail: true,
    trailLength: F_TRAIL, currentTime: CT,
    updateTriggers: { getPath: FTICK, getTimestamps: FTICK, getColor: [FTICK, DOSE], getWidth: [FTICK, DOSE] },
    /* Mélange additif pour l'ambre seulement : en couleurs de quartier, il
       blanchissait tout Manhattan et la teinte disparaissait. */
    // Pas de mélange additif : il empilait Manhattan jusqu'au blanc pur.
    parameters: { depthTest: false },
  }));
  return out;
}
function flowKey() {
  const el = document.getElementById("flowkey");
  if (!el) { return; }
  el.querySelectorAll("button").forEach(b => b.setAttribute("aria-pressed",
    b.dataset.d ? b.dataset.d === DOSE : +b.dataset.v === PITCH));
  el.querySelector(".fk-scale").innerHTML =
    '<i style="background:linear-gradient(90deg,rgb(' + F_LOW + '),rgb(' + F_MID + '),rgb(' + F_HIGH + '))"></i><span>peu → beaucoup de courses</span>';
}
const LABEL_LIFT = 3200;
function labelLeaders() {
  const pts = SECTORS.map(a => LABEL_POS[a] || CITY.lonlat[a])
    .concat(AIRPORTS.map(d => [d.lon, d.lat, d.rgb]))
;
  return new deck.LineLayer({
    id: "label-leaders", data: pts, pickable: false,
    getSourcePosition: p => [p[0], p[1], ROAD_Z],
    getTargetPosition: p => [p[0], p[1], ALT + LABEL_LIFT - 120],
    /* Gris pour les quartiers, bleu de l'aéroport pour LGA et JFK. */
    getColor: p => p[2] ? p[2].concat([220])
      : NIGHT ? [165, 160, 152, 200] : [44, 40, 62, 150],
    getWidth: 1, widthUnits: "pixels",
    parameters: { depthTest: false },
  });
}
function layers() {
  /* Plus de taxi qui roule : les chevrons et la voiture laissent la place
     à la masse fixe de toutes les courses. */
  const drop = ['dests', 'focus-halo', 'focus', 'focus-edge', 'air-ring'],  names = ['zone-text', 'air-icon', 'air-text', 'far-text', 'far-icon', 'far-air', 'isle-text'];
  const out = STATIC.filter(l => !drop.includes(l.id) && !names.includes(l.id));
  if (OD.length) { out.push(...flowLayer()); }
  /* Les noms montent au-dessus des courants, reliés au sol par un trait
     gris : sans cela les lignes jaunes passaient dessus et on ne les lisait
     plus. */
  out.push(labelLeaders());
  out.push(...STATIC.filter(l => names.includes(l.id)));
  return out;
}

/* Le cadrage est calculé et non demandé à fitBounds : celui-ci raisonne en
   vue de dessus, et sous 54 degrés d'inclinaison la ville sortait trois fois
   trop petite. On cadre sur les centres de secteurs, pas sur les polygones :
   la pointe du Queens tirait l'emprise si loin que Manhattan tombait à
   quelques pixels. */
function fitted() {
  /* La légende d'abord : sa hauteur décide de celle de la carte. */
  timeKey();
  const el = document.getElementById("city");
  const W = el.clientWidth || 600;
  let w = 180, s = 90, e = -180, n = -90;
  /* Les nœuds d'aéroport entrent dans l'emprise : JFK est à l'est du Queens,
     et sans lui dans le calcul les taxis qui s'y posent tombaient hors
     cadre. Le cadrage recule de quelques pour cent, c'est le prix. */
  const pts = SECTORS.filter(a => !['Bronx', 'Staten Island', 'EWR'].includes(CITY.order[a]))
                     .map(a => CITY.lonlat[a])
                     .concat(AIRNODE.map(d => d.lonlat));
  for (const c of pts) {
    if (c[0] < w) { w = c[0]; }
    if (c[0] > e) { e = c[0]; }
    if (c[1] < s) { s = c[1]; }
    if (c[1] > n) { n = c[1]; }
  }
  const mx = (e - w) * 0.17, my = (n - s) * 0.17;
  w -= mx; e += mx; s -= my; n += my;
  VIEWSTATE = { longitude: (w + e) / 2 - 0.022, latitude: (s + n) / 2 - 0.008,
                zoom: Math.log2(0.98 * W * 360 / (512 * (e - w))),
                pitch: PITCH, bearing: VIEWBEAR };
  /* Le calcul ci-dessus ne regarde que la largeur. Depuis que le bloc suit
     la hauteur de l'écran, il est plus large que haut et JFK, devenu un
     départ qu'on survole, tombait sous le bord inférieur. À chaque tour, la
     vue est recentrée sur les nœuds dans le cadre utile (titre et clé
     déduits), puis reculée d'un cran tant qu'un nœud en sort. Recentrer
     d'abord évite de reculer pour rien : la vue laissait un bandeau vide
     en haut. */
  /* En haut, la place d'une pastille : elle se pose au-dessus de son nœud,
     et les nœuds du nord la poussaient sous le titre. */
  const H = el.clientHeight || 400, M = 26;
  const top = HEAD + 70, bot = H - LEGH - M;
  for (let k = 0; k < 80; k++) {
    const vp = new deck.WebMercatorViewport({ ...VIEWSTATE, width: W,
                                              height: H });
    const q = pts.map(c => vp.project([c[0], c[1], ROAD_Z]));
    const xs = q.map(v => v[0]), ys = q.map(v => v[1]);
    const x0 = Math.min(...xs), x1 = Math.max(...xs);
    const y0 = Math.min(...ys), y1 = Math.max(...ys);
    const c = vp.unproject([W / 2 + (x0 + x1) / 2 - W / 2,
                            H / 2 + (y0 + y1) / 2 - (top + bot) / 2]);
    VIEWSTATE.longitude = c[0];
    VIEWSTATE.latitude = c[1];
    if (x1 - x0 < W - 2 * M && y1 - y0 < bot - top) { break; }
    VIEWSTATE.zoom -= 0.04;
  }
  /* Le cadrage ci-dessus garde tous les nœuds dans le cadre, JFK compris,
     et laissait la ville petite. On serre d'un cran : les aéroports peuvent
     toucher le bord, Manhattan gagne en taille. */
  VIEWSTATE.zoom += 0.8;
  /* Et on recentre vers Midtown, où passent la plupart des courants. */
  const mid = CITY.lonlat[CITY.order.indexOf("Midtown")];
  if (mid) {
    VIEWSTATE.longitude += (mid[0] - VIEWSTATE.longitude) * 0.45;
    VIEWSTATE.latitude += (mid[1] - VIEWSTATE.latitude) * 0.45;
  }
  /* Les aéroports et les trois secteurs de Manhattan doivent rester dans le
     cadre : on recule d'un cran tant que l'un d'eux en sort. */
  const keep = AIRNODE.map(d => d.lonlat).concat(["Downtown", "Midtown", "Uptown", "Harlem & North"]
    .map(n => CITY.lonlat[CITY.order.indexOf(n)]).filter(Boolean));
  /* Recentre sur ces repères et dit s'ils tiennent. JFK peut descendre
     jusqu'au bord bas : la légende est à gauche, lui à droite. */
  const fits = () => {
    const vp = new deck.WebMercatorViewport({ ...VIEWSTATE, width: W, height: H });
    // Le sol et l'étiquette levée : c'est le nom qui doit tenir sous le titre.
    const q = keep.map(c => vp.project([c[0], c[1], ROAD_Z]))
      .concat(keep.map(c => vp.project([c[0], c[1], ALT + LABEL_LIFT])));
    const xs = q.map(v => v[0]), ys = q.map(v => v[1]);
    const x0 = Math.min(...xs), x1 = Math.max(...xs);
    const y0 = Math.min(...ys), y1 = Math.max(...ys);
    const t = HEAD + 16, b = H - 8;
    const c = vp.unproject([(x0 + x1) / 2, (y0 + y1) / 2 - (t + b) / 2 + H / 2]);
    VIEWSTATE.longitude = c[0]; VIEWSTATE.latitude = c[1];
    return x1 - x0 < W - 2 * M && y1 - y0 < b - t;
  };
  // Serré au plus près : on avance tant que tout tient, puis on recule.
  for (let k = 0; k < 60 && fits(); k++) { VIEWSTATE.zoom += 0.02; }
  for (let k = 0; k < 60 && !fits(); k++) { VIEWSTATE.zoom -= 0.02; }
  /* Newark et Staten Island ne sont nommés que si leur nom tient dans le
     cadre : coupé au bord, il faisait une erreur. */
  { const vp = new deck.WebMercatorViewport({ ...VIEWSTATE, width: W, height: H });
    FARSEEN = (CITY.order || []).filter((n, k) => {
      const c = n === "Staten Island" ? [-74.072, 40.632] : CITY.lonlat[k];
      const q = c && vp.project([c[0], c[1], ROAD_Z]);
      // Proche du cadre suffit : le nom est ramené dedans plus bas.
      const ok = q && q[0] > -60 && q[0] < W + 60 && q[1] > HEAD - 40 && q[1] < H + 40;
      /* Staten Island : le nom se pose sur la partie visible de l'île, à
         soixante pixels de sa rive est, sans sortir du cadre. */
      if (ok && n === "Staten Island") {
        SI_AT = vp.unproject([Math.max(55, q[0] - 60),
                              Math.min(H - LEGH - 14, Math.max(HEAD + 20, q[1] + 14))],
                             { targetZ: ROAD_Z });
      }
      if (ok && n === "EWR") {
        EWR_AT = vp.unproject([Math.min(W - 30, Math.max(30, q[0])),
                               Math.min(H - LEGH - 14, Math.max(HEAD + 24, q[1]))],
                              { targetZ: ROAD_Z });
      }
      return ok;
    }); }
  return VIEWSTATE;
}

/* Les emprises sont dilatées autour de leur centre : la hauteur grossit, pas
   la largeur, et les tours sortaient comme des aiguilles. */
function fatten() {
  for (const d of CITY.bld) {
    let cx = 0, cy = 0;
    for (const p of d.p) { cx += p[0]; cy += p[1]; }
    cx /= d.p.length; cy /= d.p.length;
    d.p = d.p.map(p => [cx + (p[0] - cx) * FOOT, cy + (p[1] - cy) * FOOT]);
  }
}

const SHORT = ["Downtown", "Midtown", "Uptown", "Harlem", "Queens",
               "Brooklyn", "Bronx", "SI", "EWR"];

async function boot() {
  CITY = await (await fetch(staticUrl("nyc_city.json"))).json();
  /* Tous les trajets zone à zone, moyenne de la période : [origine,
     destination, courses/h, durée médiane en minutes]. */
  { const fl = await (await fetch(staticUrl("nyc_flows.json"))).json();
    // ODIR garde les trajets orientés : OD est réécrit plus bas en paires.
    ZC = fl.zc; OD = fl.od; ODIR = fl.od; }
  /* Les points voyagent dans le sens des courses : un jeu par trajet
     orienté. Un gros flux a des points plus gros et plus nombreux ; le
     temps du parcours suit la durée médiane comptée du trajet, donc un
     point lent est un trajet long. */
  DIR = odNow();
  DMAX = Math.max(...DIR.map(f => f[2]));
  /* Chaque course devient une comète : une tête nette et une traîne qui
     s'efface, dessinées par le GPU (TripsLayer). Le nombre de comètes par
     boucle suit le débit ; leur temps de parcours suit la durée médiane du
     trajet, donc une comète lente est une course longue. */
  for (const f of DIR) {
    const share = Math.sqrt(f[2] / DMAX);
    /* Plus lent qu'avant : des étincelles filaient trop vite pour se lire
       comme une circulation. */
    const T = Math.max(3.5, Math.min(30, f[3] * 0.6));
    /* Comètes par boucle proportionnelles aux courses : sous une comète,
       le trajet est tiré au sort à hauteur de son poids. Une paire à une
       course par mois n'apparaît presque jamais, comme dans la rue. */
    const want = 0.25 * f[2] * LOOP;
    const n = Math.floor(want) + (Math.random() < want % 1 ? 1 : 0);
    const a = ZC[f[0]], b = ZC[f[1]];
    const path = [[a[0], a[1], ROAD_Z + 10], [b[0], b[1], ROAD_Z + 10]];
    const off = Math.random();
    for (let k = 0; k < n; k++) {
      /* Départs réguliers, pas au hasard : une file de taxis espacés, pas
         un crépitement. Seul le décalage d'ensemble est tiré. */
      const t0 = ((k + 0.5) / n + off) % 1 * LOOP;
      const w = 0.9 + 1.7 * share;
      PARTS.push({ f: f, a: a, path: path, ts: [t0, t0 + T], w: w, k: k });
      /* La comète qui chevauche la fin de boucle repart aussi au début. */
      if (t0 + T > LOOP) { PARTS.push({ f: f, a: a, path: path, ts: [t0 - LOOP, t0 - LOOP + T], w: w, k: k }); }
    }
  }
  /* Une ligne par paire de zones : l'aller et le retour sont additionnés,
     la durée est la moyenne de leurs médianes pondérée par les courses. */
  const pair = {};
  for (const f of OD) {
    if (f[0] === f[1] || !ZC[f[0]] || !ZC[f[1]]) { continue; }
    const k = f[0] < f[1] ? f[0] + "-" + f[1] : f[1] + "-" + f[0];
    const q = pair[k] || (pair[k] = [Math.min(f[0], f[1]), Math.max(f[0], f[1]), 0, 0]);
    q[2] += f[2]; q[3] += f[2] * f[3];
  }
  OD = Object.values(pair).map(q => [q[0], q[1], q[2], q[3] / q[2]])
             .sort((x, y) => x[2] - y[2]);
  VMAX = Math.max(...OD.map(f => f[2]));
  TINT = CITY.order.map(name => {
    const c = rgb(META.areaColors[name] || C.dim);
    return [SLAB[0] + (c[0] - SLAB[0]) * MUTE,
            SLAB[1] + (c[1] - SLAB[1]) * MUTE,
            SLAB[2] + (c[2] - SLAB[2]) * MUTE];
  });
  GROUND = TINT.map(c => [
    SCENE_BG[0] + (c[0] - SCENE_BG[0]) * GROUND_A,
    SCENE_BG[1] + (c[1] - SCENE_BG[1]) * GROUND_A,
    SCENE_BG[2] + (c[2] - SCENE_BG[2]) * GROUND_A]);
  SPACED = SHORT.map(n => n.toUpperCase().split("").join(" "));
  AIRNODE = (CITY.air && CITY.air.node) || [];
  AIRS = AIRNODE.map((n, k) => CITY.lonlat.length + k);
  AIRPORTS = AIRNODE.map((n, k) => ({
    code: n.code, lon: n.lonlat[0], lat: n.lonlat[1], s: AIRS[k], area: n.area,
    rgb: rgb((META.areaColors || {})[n.area] || C.dim) }));
  fatten();
  deckgl = new deck.DeckGL({
    container: "city",
    initialViewState: fitted(),
    /* La molette appartient à la page : un bloc posé dans une grille qui
       défile ne doit pas happer le défilement. */
    controller: { scrollZoom: false, dragPan: true, dragRotate: true,
                  doubleClickZoom: true, touchZoom: true, keyboard: false },
    effects: (deck.LightingEffect && deck.DirectionalLight
              && deck.AmbientLight)
      /* Une seule lumière, de jour comme de nuit : la maquette de ville est
         une carte et non une scène, et c'est le ruban qui porte la nuit.
         Une rasante propre à la nuit avait été posée ici par erreur. */
      ? [new deck.LightingEffect({
          amb: new deck.AmbientLight({ color: [246, 244, 252],
                                       intensity: 0.95 }),
          key: new deck.DirectionalLight({ color: [248, 246, 255],
                 intensity: 0.55, direction: [-1.1, -2.2, -2.0] }) })]
      : [],
    layers: [],
  });
  const el = document.getElementById("city");
  if (window.ResizeObserver) {
    new ResizeObserver(() => {
      if (el.clientWidth && el.clientHeight) {
        deckgl.setProps({ initialViewState: fitted() });
        build();
      }
    }).observe(el);
  }
  build();
  frame();
}

/* Les trajets de l'heure choisie, ou de la journée entière : [origine,
   destination, courses/h, durée]. À une heure donnée, seules les paires
   qui ont leur détail horaire sont tracées (97 % des courses). */
/* Avec une zone choisie, ses départs ou ses arrivées selon le bouton du
   ruban ; les traits vont toujours dans le sens de la course. */
function odNow() {
  const h = S.hour ?? null, k = S.dir === "in" ? 1 : 0;
  return ODIR.filter(f => f[0] !== f[1] && ZC[f[0]] && ZC[f[1]]
                        && (!ZONE || ZC[f[k]][2] === ZONE)
                        && (h == null || (f[4] && f[4][h] > 0)))
    .map(f => [f[0], f[1], h == null ? f[2] : f[4][h], f[3]]);
}
let HOUR_SEEN = null;
function onState() {
  if (!CITY) { return; }
  const key = (S.hour ?? "") + "|" + (S.dir || "out");
  if (key !== HOUR_SEEN) { HOUR_SEEN = key; onZone(); }
  build();
}
/* Un autre quartier : le sol se rallume, et les courants ne gardent que les
   courses qui partent de lui. */
function onZone() {
  if (!CITY) { return; }
  DIR = odNow();
  FPARTS = [];
  /* Un quartier sans liaison laisse la carte sans courants plutôt que de
     tirer des particules dans un champ vide. */
  if (DIR.length) { buildField(); }
  STATIC = staticLayers();
}
function onHoverZone() { if (CITY) { STATIC = staticLayers(); } }

function frame(now) {
  if (deckgl && ROUTES.length) {
    const t = now || 0;
    const dt = started ? Math.min(90, t - started) : 16;
    started = t;
    refresh(false);
    arrowsAdvance(dt);
    deckgl.setProps({ layers: layers() });
    placeSigns();
  }
  requestAnimationFrame(frame);
}
</script>

"""


# ---------------------------------------------------------------------------
# Composant 3 — le ruban de barres qui défile
# ---------------------------------------------------------------------------
_PROFILE = r"""
<canvas id="cv" style="position:absolute; inset:0; width:100%; height:100%;"></canvas>
<script>
const cv = document.getElementById("cv");
const ctx = cv.getContext("2d");
/* Le ruban est figé : les vingt-quatre heures de la journée type, côte à
   côte sur toute la largeur, sans fenêtre ni défilement. Il ne suit plus le
   bouton de cycle, seulement celui de la mesure. */
const N = 24;

function size() {
  const r = window.devicePixelRatio || 1;
  cv.width = cv.clientWidth * r;
  cv.height = cv.clientHeight * r;
  ctx.setTransform(r, 0, 0, r, 0, 0);
}
window.addEventListener("resize", () => { size(); if (READY) { draw(); } });

function boot() {
  size();
  /* La valeur d'une heure se lit au survol : plus de barre allumée pour la
     porter au-dessus d'elle. */
  cv.addEventListener("mousemove", e => {
    if (!META) { return; }
    const r = cv.getBoundingClientRect();
    const i = Math.floor((e.clientX - r.left) / (r.width / N));
    if (i < 0 || i >= N) { tipAt(0, 0, null); return; }
    const v = series().vals[i] * META.cycles.hour.scales[S.measure];
    tipAt(e.clientX, e.clientY, "<b>" + META.cycles.hour.labels[i] + "</b><br>"
      + fmt(v, S.measure));
  });
  cv.addEventListener("mouseleave", () => tipAt(0, 0, null));
  /* Un clic sur un immeuble choisit son heure pour tout le dashboard ; un
     second clic sur la même rend la journée entière. */
  /* Un clic à côté des immeubles, dans le ciel, ou Échap, rend la journée
     entière : il faut un endroit où cliquer pour annuler. */
  const hitAt = e => {
    const r = cv.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
    return HITS.findIndex(h => h && x >= h.x0 && x <= h.x1 && y >= h.top - 6 && y <= h.bot + 18);
  };
  cv.addEventListener("click", e => {
    if (!META) { return; }
    const i = hitAt(e);
    const hour = i < 0 || i === S.hour ? null : i;
    if (hour !== (S.hour ?? null)) { channel.postMessage({ type: "hour", hour }); }
  });
  cv.addEventListener("mousemove", e => { cv.style.cursor = hitAt(e) >= 0 || S.hour != null ? "pointer" : ""; });
  document.addEventListener("keydown", e => {
    if (e.key === "Escape" && S.hour != null) { channel.postMessage({ type: "hour", hour: null }); }
  });
  onState();
  if (NIGHT && !CALM) { frame(); }
}

/* Le titre dit ce qui est tracé, et seulement cela. Il change avec la
   mesure allumée, puisque c'est elle qui change ce qui est tracé. */
/* Le jour, le dessin ne change qu'avec la mesure. La nuit, une boucle
   d'images fait battre les feux de sommet, sauf si le système demande
   moins de mouvement. */
/* Le secteur survolé sur la carte ou le ruban prime sur le secteur choisi,
   le temps du survol. */
function zoneNow() { return HOVERZ || ZONE; }
let HITS = [];   // la silhouette cliquable de chaque immeuble, posée par draw()
function onState() {
  const z = zoneNow();
  headTitle(MEASURE_TITLE[S.measure]
            + (z ? (S.dir === "in" ? " · arrivées à " : " · départs de ") + z : "")
            + (S.hour == null ? "" : " · " + META.cycles.hour.labels[S.hour]));
  draw();
}
function onZone() { onState(); }
function onHoverZone() { onState(); }
function frame() { draw(); requestAnimationFrame(frame); }

function totals(step) {
  /* Somme sur toutes les zones : le ruban parle de la ville entière, la
     carte parle de chaque quartier. Les deux mesures sont des quantités, et
     une somme de quantités a un sens.

     La repondération par les courses qui vivait ici n'a plus d'objet : elle
     ne servait qu'à la distance moyenne, qu'additionner donnait 573,7 mi à
     5 h — la somme de quatre-vingt-dix-huit moyennes de zones, un nombre
     sans unité, là où la ville roule 5,65 mi par course. */
  const n = N, idx = step;
  /* Arrivées : la journée du quartier vue de l'arrivée, en unités réelles,
     ramenée à l'échelle du binaire que draw() réapplique. */
  if (zoneNow() && S.dir === "in") {
    return META.profileIn[zoneNow()][S.measure][idx]
         / META.cycles.hour.scales[S.measure];
  }
  const a = SERIES.hour[S.measure];
  let s = 0;
  for (let z = 0; z < Z; z++) {
    if (zoneNow() && META.zones[z].area !== zoneNow()) { continue; }
    s += a[z * n + idx];
  }
  return s;
}

let cache = { key: "", max: 1, vals: [] };
function series() {
  const key = S.measure + "|" + zoneNow() + "|" + (S.dir || "out");
  if (cache.key !== key) {
    const vals = [];
    for (let i = 0; i < N; i++) { vals.push(totals(i)); }
    cache = { key: key, vals: vals, max: Math.max(...vals) };
  }
  return cache;
}

/* Un entier pseudo-aléatoire mais stable, dérivé des seuls indices. Les
   fenêtres allumées d'une tour ne doivent pas changer d'une trame à
   l'autre : avec Math.random() le ruban aurait clignoté soixante fois par
   seconde. Même barre, mêmes fenêtres, toujours. */
function hash(a, b, c) {
  let h = (a * 73856093) ^ (b * 19349663) ^ (c * 83492791);
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return (h ^ (h >>> 16)) >>> 0;
}

const NIGHT = CFG.mode === "dark";

/* La profondeur. Chaque barre gagne une joue à droite et un toit au-dessus,
   décalés d'un vecteur constant. Constant est le mot — c'est une axonométrie
   et non une perspective, donc deux barres de même hauteur font la même
   hauteur à l'écran où qu'elles soient dans la file, et la hauteur reste la
   mesure. Un point de fuite, lui, aurait rétréci les barres du fond.

   Le vecteur monte vers la droite : la lumière vient de la gauche dans tout
   le tableau de bord, donc la joue visible est celle de l'ombre et le toit
   prend la lumière.

   Cinq pixels, et non neuf. La profondeur ne se prend pas en plus de la
   barre, elle se prend dedans : la face est rétrécie d'autant, donc le
   prisme occupe exactement la place que le rectangle occupait avant. À neuf
   pixels ajoutés à une face de vingt-six, chaque barre grossissait d'un
   tiers et la file se resserrait — ce n'est pas le même ruban. */
const DEPTH_X = 5, DEPTH_Y = -3;

function quad(p) {
  ctx.beginPath();
  ctx.moveTo(p[0], p[1]);
  for (let i = 2; i < p.length; i += 2) { ctx.lineTo(p[i], p[i + 1]); }
  ctx.closePath();
  ctx.fill();
}

/* La peau d'une barre : un immeuble, et le ruban entier une rue.

   Une seule peau pour les deux mesures. La liasse de billets qui servait
   aux revenus a été abandonnée : l'objet n'a pas à dire la mesure, le titre
   et le nombre du pas courant le disent déjà, et deux peaux faisaient deux
   dessins à tenir pour une seule série.

   Règle qui ne se négocie pas : le sommet de la silhouette reste à `bh`.
   Les retraits, les édicules, les flèches et les corniches se prennent sur
   la largeur ; les halos sont coupés au sommet du volume. Une barre qui
   mentirait d'un pixel sur sa hauteur ne serait plus une barre, et le ruban
   se lit en hauteur. */

/* Une seule famille de couleur, quatre valeurs. Un histogramme est une
   série : ses barres doivent se lire comme un même objet mesuré vingt-quatre
   fois, et non comme vingt-quatre immeubles d'un quartier. La pierre, la
   brique et le sable mettaient quatre teintes franches dans la file, et la
   file cessait d'être une série.

   Reste le bleu, du plus clair au plus profond : quatre valeurs dans un
   intervalle de teinte de douze degrés, à saturation basse. La variation se
   fait en clarté, où l'œil la lit comme de la distance et non comme une
   catégorie. */
const MATIERES = {
  light: [[208, 42, 52], [212, 44, 45], [216, 46, 38], [220, 48, 32]],
  dark: [[212, 44, 22], [216, 46, 19], [220, 48, 16], [224, 50, 13]]
};

function hsl(h, s, l, a) {
  const H = ((h % 360) + 360) % 360;
  const S2 = Math.max(0, Math.min(100, s));
  const L2 = Math.max(0, Math.min(100, l));
  return "hsla(" + H.toFixed(1) + "," + S2.toFixed(1) + "%,"
    + L2.toFixed(1) + "%," + (a === undefined ? 1 : a) + ")";
}

/* Les lampes de la ville, en teinte/saturation/clarté. Le fond est le blanc
   chaud des bureaux ; le blanc froid est le tube fluorescent ; le vert est
   celui des lampes à vapeur de mercure qui éclairent les terrasses et les
   paliers ; le rouge est le feu d'obstacle du sommet. */
const CHAUD = [44, 40, 87], FROID = [202, 20, 91],
      VERT = [146, 46, 66], ROUGE = [6, 74, 66];
function teinte(c, al) { return hsl(c[0], c[1], c[2], al); }
function rnd(idx, k) { return (hash(idx, k, 17) % 1000) / 1000; }

/* Les lumières ne suivent pas l'effacement de la masse. Une barre lointaine
   recule à 0,62 d'opacité, et sous ce voile ses fenêtres tombaient à rien ;
   or une ville de nuit perd ses volumes dans la distance, pas ses lumières —
   ce sont elles qu'on voit en dernier. Le mur recule donc à `a`, les lumières
   restent à 1. */
function aLum() { return 1; }

/* Le halo d'une lampe. Il est coupé au-dessus de `yMin` : une lueur qui
   monterait plus haut que le sommet ferait mentir la hauteur, qui est la
   valeur. */
function halo(cx, cy, c, alpha, r, yMin) {
  const g = ctx.createRadialGradient(cx, cy, 0, cx, cy, r);
  g.addColorStop(0, teinte(c, alpha));
  g.addColorStop(1, teinte(c, 0));
  const y0 = (yMin === undefined) ? cy - r : Math.max(yMin, cy - r);
  ctx.globalAlpha = 1;
  ctx.fillStyle = g;
  ctx.fillRect(cx - r, y0, r * 2, cy + r - y0);
}

/* Une lampe : son halo, puis son point. C'est le halo qui fait la brillance —
   un point seul reste un pixel, quelle que soit sa clarté. */
function lampe(cx, cy, c, intensite, a, r, yMin) {
  halo(cx, cy, c, Math.min(0.7, intensite * 0.6) * a, r, yMin);
  ctx.globalAlpha = Math.min(1, a * intensite);
  ctx.fillStyle = teinte(c);
  ctx.fillRect(cx - 0.65, cy - 0.65, 1.3, 1.3);
}

/* Les lampes de toiture. Un palier étroit, un édicule, une flèche : ces
   volumes sont trop minces pour porter des fenêtres, et c'est justement là
   que la ville pose ses lampes — projecteurs de couronnement, balisage de
   terrasse. Le vert y revient souvent : c'est la vapeur de mercure. */
function toitures(x, y, w, idx, k, a) {
  const n = w < 5 ? 1 : (w < 9 ? 2 : 3);
  for (let i = 0; i < n; i++) {
    if (hash(idx, k * 13 + i, 51) % 100 > 64) { continue; }
    const px = x + (n === 1 ? w / 2 : 1 + i * (w - 2) / (n - 1));
    const c = (hash(idx, k * 13 + i, 53) % 100 < 34) ? VERT : CHAUD;
    const inten = 0.55 + (hash(idx, i, 52) % 45) / 100;
    lampe(px, y + 1.4, c, inten, aLum(a), 2.8, y);
  }
}

/* La joue est dans l'ombre, mais une façade latérale n'est pas éteinte :
   elle porte les mêmes fenêtres, vues de biais. Deux colonnes suffisent à
   cette profondeur, et elles sont deux fois plus faibles que la face —
   différentes, mais visibles. Les points suivent le vecteur de profondeur,
   donc ils montent avec la joue. */
function jouePoints(x, y, w, hh, idx, a, seuil) {
  if (DEPTH_X < 3) { return; }
  const pasV = 2.8, aL = aLum(a);
  const lignes = Math.max(1, Math.floor((hh - 3.5) / pasV));
  for (let r = 0; r < lignes; r++) {
    for (let c = 0; c < 2; c++) {
      const t = (c === 0) ? 0.3 : 0.72;
      if (hash(idx, r * 11 + c, 61) % 100 > seuil * 0.62) { continue; }
      const f = hash(idx, r * 11 + c, 62) % 100;
      ctx.globalAlpha = aL * (0.18 + (f % 32) / 100);
      ctx.fillStyle = teinte((f % 9 === 0) ? FROID : CHAUD);
      ctx.fillRect(x + w + t * DEPTH_X, y + 2.6 + r * pasV + t * DEPTH_Y, 1, 1);
    }
  }
}

/* La matière d'une barre : tirée à l'indice, puis nuancée d'immeuble en
   immeuble. Deux voisins de même matière ne sont donc pas de la même
   couleur, ce qui est le cas dans une rue. */
let EXTREME = {};
const X_HIGH = NIGHT ? { h: 142, s: 26, l: 38 } : { h: 142, s: 24, l: 54 };
const X_LOW = NIGHT ? { h: 4, s: 36, l: 42 } : { h: 4, s: 34, l: 58 };
function matiere(idx, here) {
  const tbl = MATIERES[NIGHT ? "dark" : "light"];
  const b = tbl[hash(idx, 3, 5) % tbl.length];
  const h = b[0] + (rnd(idx, 11) - 0.5) * 6;
  let s = b[1] + (rnd(idx, 12) - 0.5) * 4;
  let l = b[2] + (rnd(idx, 13) - 0.5) * 6;
  /* Le pas courant garde le relief de sa matière : il ne change pas de
     couleur, il change de place dans l'échelle des clartés. */
  if (here) { l = NIGHT ? l + 34 : l - 24; s = s + (NIGHT ? -2 : 6); }
  /* Le plus haut en vert, le plus bas en rouge : on les trouve d'un coup
     d'œil, et leur chiffre prend la même couleur. */
  if (EXTREME[idx]) { return EXTREME[idx]; }
  return { h: h, s: s, l: l };
}

/* Les trois faces d'un même volume. Le toit regarde le ciel : il monte en
   clarté et refroidit. La joue est dans l'ombre : elle descend et se
   réchauffe à peine, comme une paroi qui ne reçoit que la lumière renvoyée
   par la rue. */
function faces(m) {
  return {
    face: m,
    toit: { h: m.h - 6, s: m.s * 0.92, l: m.l + (NIGHT ? 9 : 12) },
    joue: { h: m.h + 4, s: m.s * 1.06, l: m.l - (NIGHT ? 7 : 13) }
  };
}

/* Un volume : joue et toit d'abord, face ensuite — la face est le plan le
   plus proche, elle recouvre ce qui dépasse. */
function villeBlock(x, y, w, hh, m, a) {
  const F = faces(m);
  ctx.globalAlpha = a;
  ctx.fillStyle = hsl(F.joue.h, F.joue.s, F.joue.l);
  quad([x + w, y, x + w + DEPTH_X, y + DEPTH_Y,
        x + w + DEPTH_X, y + DEPTH_Y + hh, x + w, y + hh]);
  ctx.fillStyle = hsl(F.toit.h, F.toit.s, F.toit.l);
  quad([x, y, x + DEPTH_X, y + DEPTH_Y,
        x + w + DEPTH_X, y + DEPTH_Y, x + w, y]);
  /* La face n'est pas un aplat : un dégradé vertical très court, clair en
     haut, du ciel qui tombe sur la paroi. Trois points de clarté, pas un
     voile blanc. */
  const g = ctx.createLinearGradient(0, y, 0, y + hh);
  g.addColorStop(0, hsl(m.h, m.s, m.l + 3.5));
  g.addColorStop(1, hsl(m.h, m.s, m.l - 2.5));
  ctx.fillStyle = g;
  ctx.fillRect(x, y, w, hh);
  /* L'arête du coin, dans la couleur de l'ombre et non en noir. */
  if (hh > 3) {
    ctx.fillStyle = hsl(F.joue.h, F.joue.s, F.joue.l - 4, 0.7);
    ctx.fillRect(x + w - 1, y, 1, hh);
  }
  /* Le couronnement : la matière éclaircie, pas du blanc. */
  if (hh > 4) {
    ctx.fillStyle = hsl(m.h, m.s * 0.9, m.l + (NIGHT ? 14 : 16), 0.85);
    ctx.fillRect(x, y, w, 1);
  }
}

/* Les travées. Un immeuble est découpé en bandes verticales par des meneaux
   d'un pixel ; c'est la travée, et non le carré de fenêtre, qui est l'unité
   de la façade. La nuit, la façade devient un semis de points ; le jour,
   elle ne porte qu'un reflet de ciel. */
function travees(x, y, w, hh, idx, m, a) {
  /* La trame se resserre quand la face est étroite, au lieu de s'éteindre.
     Le pas de 2,6 a été réglé sur une maquette large de 543 pixels, où la
     face fait quinze pixels. Le bloc du dashboard en fait moins de quatre
     cents sur un écran étroit, la face tombe à sept, et sous l'ancien
     seuil de neuf la façade et la joue perdaient toutes leurs lumières
     d'un coup — c'est ce qu'on voyait en production. Une tour éteinte
     n'est pas une tour vue de loin, c'est une tour sans nuit. */
  const etroit = w < 9;
  /* Le jour garde son seuil : une façade claire ne porte qu'un reflet, et
     à cette largeur le reflet et ses meneaux ne seraient que du bruit. La
     nuit descend plus bas, parce qu'une lumière, elle, se voit encore. */
  if (w < 5 || hh < 10) { return; }
  const n = Math.max(2, Math.round(w / 5.2));
  const pad = etroit ? 0.8 : 1.6;
  const inner = w - pad * 2;
  const bwT = inner / n;
  let k;
  /* Les meneaux, à peine marqués : ils donnent le rythme, pas le dessin. De
     jour seulement — la nuit, une façade n'a plus de meneaux, elle n'a que
     ses fenêtres allumées. */
  if (!NIGHT) {
    ctx.globalAlpha = a * 0.4;
    ctx.fillStyle = hsl(m.h, m.s, m.l - 8, 0.42);
    for (k = 1; k < n; k++) {
      ctx.fillRect(x + pad + k * bwT - 0.5, y + 2, 0.8, hh - 3);
    }
  }
  if (NIGHT) {
    /* La nuit, une façade de Manhattan est un nuage de points : beaucoup de
       petites lumières, la plupart faibles, quelques-unes franches. Les
       grandes travées allumées d'un bloc étaient une invention — une photo
       de nuit n'en montre pas.

       La cellule fait 1,3 sur 1,1 pixel sur une trame de 2,6 sur 2,8 : assez
       petite pour que l'œil voie un semis et non une grille.

       Cinq régimes, tirés par immeuble, qui font les motifs : la tour de
       bureaux presque pleine, celle qui s'est vidée, celle qui n'éclaire que
       des étages entiers — les plateaux encore occupés —, celle dont seul le
       noyau central reste allumé autour des ascenseurs, et la tour
       entièrement allumée, qu'il y a toujours dans une skyline et qui donne
       l'échelle des autres.

       La lumière est pâle et non ambre : un blanc chaud à 40 de saturation,
       et un blanc froid de tube fluorescent une fois sur sept. L'orange
       saturé d'une photo surexposée n'est pas ce qu'on voit à l'œil. */
    const pasH = etroit ? 1.9 : 2.6, pasV = etroit ? 2.3 : 2.8;
    const cols = Math.max(1, Math.floor(inner / pasH));
    const lignes = Math.max(1, Math.floor((hh - 3.5) / pasV));
    const regime = hash(idx, 41, 7) % 5;
    const seuil = [95, 78, 44, 64, 50][regime];
    const aL = aLum(a);
    const noyauL = Math.max(0.6, cols / 4);
    /* Une façade sur cinq passe au vert sur ses derniers étages : la vapeur
       de mercure des terrasses et des paliers. */
    const vert = hash(idx, 53, 19) % 100 < 22;
    for (let r2 = 0; r2 < lignes; r2++) {
      /* Le régime des plateaux : un étage sur deux reste noir, et c'est tout
         l'étage — ce sont des bureaux, pas des logements. */
      if (regime === 3 && hash(idx, r2, 21) % 100 > 55) { continue; }
      for (k = 0; k < cols; k++) {
        const noyau = regime === 4 && Math.abs(k - (cols - 1) / 2) <= noyauL;
        const tir = hash(idx, r2 * 37 + k, 23) % 100;
        if (!(tir < seuil || (noyau && tir < 86))) { continue; }
        const fort = hash(idx, r2 * 37 + k, 29) % 100;
        const vif = fort < 13;
        /* Façade bleu nuit profond : les fenêtres faibles montent d'un cran
           pour rester lisibles dessus. */
        let al = vif ? 1 : 0.5 + (fort % 44) / 100;
        let c2 = (fort % 7 === 0) ? FROID : CHAUD;
        if (vert && r2 >= lignes - 2) { c2 = VERT; al = Math.max(al, 0.75); }
        const px2 = x + pad + k * pasH + 0.4;
        const py2 = y + 2.6 + r2 * pasV;
        /* Une fenêtre sur huit est franche, et porte son halo : c'est la
           brillance. Les autres restent des points. */
        if (vif) { halo(px2 + 0.7, py2 + 0.5, c2, 0.4 * aL, 2.4, y); }
        ctx.globalAlpha = aL * al;
        ctx.fillStyle = teinte(c2);
        ctx.fillRect(px2, py2, Math.min(1.4, pasH - 1.2), 1.1);
      }
    }
    jouePoints(x, y, w, hh, idx, a, seuil);
  } else {
    /* Le jour, le verre ne s'allume pas : il renvoie le ciel. Un dégradé
       froid par travée, plus franc sur celles qui prennent la lumière de
       gauche. */
    for (k = 0; k < n; k++) {
      const bx = x + pad + k * bwT;
      const force = 0.1 + 0.16 * (1 - k / n) + (hash(idx, k, 6) % 10) / 100;
      const gg = ctx.createLinearGradient(0, y, 0, y + hh);
      gg.addColorStop(0, hsl(205, 30, 86, force));
      gg.addColorStop(0.75, hsl(205, 26, 72, force * 0.35));
      gg.addColorStop(1, hsl(205, 22, 64, 0));
      ctx.globalAlpha = a;
      ctx.fillStyle = gg;
      ctx.fillRect(bx + 0.7, y + 2, bwT - 1.4, hh - 3);
    }
  }
  ctx.globalAlpha = a;
}

/* Le genre d'immeuble, tiré à l'indice. Chaque genre rend une liste de
   volumes empilés, du socle au sommet ; la somme de leurs hauteurs fait
   exactement `bh`, et aucun ne dépasse. C'est la silhouette à retraits que
   le zonage de 1916 a imposée à Manhattan — la raison pour laquelle les
   tours de New York sont des escaliers. */
function genre(idx, bw, bh) {
  let g = hash(idx, 2, 4) % 4;
  /* En dessous de 34 pixels, un palier ferait deux pixels : les barres
     courtes ne tirent que les genres qui tiennent en petit. */
  if (bh < 34) { g = (g % 2) ? 0 : 3; }
  const blocs = [];
  if (g === 0) {                      /* la dalle et son édicule */
    const e = bh > 22 ? 5 : 0;
    blocs.push({ dx: 0, w: bw, h: bh - e, corps: true });
    if (e) { blocs.push({ dx: bw * 0.28, w: bw * 0.44, h: e }); }
  } else if (g === 1) {               /* la tour à retraits */
    const w2 = Math.max(4, bw * 0.76), w3 = Math.max(3, bw * 0.52);
    blocs.push({ dx: 0, w: bw, h: bh * 0.56, corps: true });
    blocs.push({ dx: (bw - w2) / 2, w: w2, h: bh * 0.28, corps: true });
    blocs.push({ dx: (bw - w3) / 2, w: w3, h: bh * 0.16 });
  } else if (g === 2) {               /* la tour à flèche */
    const ws = Math.max(2.5, bw * 0.26);
    blocs.push({ dx: 0, w: bw, h: bh * 0.82, corps: true });
    blocs.push({ dx: (bw - ws) / 2, w: ws, h: bh * 0.18 });
  } else {                            /* l'immeuble à corniche */
    const deb = Math.min(2, bw * 0.12);
    blocs.push({ dx: 0, w: bw, h: bh - 2.5, corps: true });
    blocs.push({ dx: -deb, w: bw + deb * 2, h: 2.5 });
  }
  return blocs;
}

/* Le feu de sommet : le feu rouge d'obstacle, qu'on voit sur toutes les
   photos de nuit de Manhattan. Une tour sur trois en porte un, et une
   flèche allumée en porte deux superposés sur son mât : un feu par barre
   en faisait une guirlande.

   Il clignote, comme un vrai balisage : une pulsation de 1,6 s, décalée
   d'une tour à l'autre pour qu'elles ne battent pas ensemble. C'est le seul
   mouvement du ruban, et il ne touche à aucune hauteur.

   C'est un balisage d'aviation, pas un ornement : il se voit de loin. Halo
   plus large que celui des fenêtres, et un point de deux pixels par-dessus
   celui de la lampe pour qu'il tienne au milieu des lumières chaudes. Le
   halo reste coupé au sommet : rien ne dépasse la valeur, pas même une
   lueur. */
function couronne(x, y, w, idx, a, fleche) {
  const tir = hash(idx, 71, 3) % 100;
  if (tir > 33) { return; }
  const cx = x + w / 2;
  const ph = (hash(idx, 73, 1) % 100) / 100;
  const bat = CALM ? 1 : 0.5 + 0.5 * Math.sin(2 * Math.PI * (Date.now() / 1600 + ph));
  const force = (fleche ? 1 : 0.88 + (hash(idx, 72, 5) % 12) / 100)
              * (0.15 + 0.85 * bat);
  const aL = aLum(a);
  lampe(cx, y + 1.8, ROUGE, force, aL, fleche ? 8.5 : 7, y);
  ctx.globalAlpha = Math.min(1, aL * force);
  ctx.fillStyle = teinte(ROUGE);
  ctx.fillRect(cx - 1, y + 0.8, 2, 2);
  if (fleche) {
    lampe(cx, y + 6.4, ROUGE, force * 0.82, aL, 3.6, y);
  }
}

/* Une barre : les volumes de son genre, du socle au sommet, puis les feux. */
function paintBar(x0, base, bw, bh, idx, here) {
  const a = ctx.globalAlpha;
  const m = matiere(idx, here);
  const blocs = genre(idx, bw, bh);
  let y = base, haut = null;
  for (let i = 0; i < blocs.length; i++) {
    const b = blocs[i];
    villeBlock(x0 + b.dx, y - b.h, b.w, b.h, m, a);
    if (b.corps) { travees(x0 + b.dx, y - b.h, b.w, b.h, idx + i * 7, m, a); }
    y -= b.h;
    /* Un volume trop mince pour des fenêtres porte des lampes : c'est la
       règle des paliers étroits, des édicules et des flèches. */
    if (NIGHT && (b.w < 9 || !b.corps)) {
      toitures(x0 + b.dx, y, b.w, idx, i, a);
    }
    haut = { x: x0 + b.dx, w: b.w, y: y };
  }
  if (NIGHT && haut && bh > 16) {
    couronne(haut.x, haut.y, haut.w, idx, a, haut.w < bw * 0.45);
  }
  ctx.globalAlpha = a;
}

/* L'horizon : une file de tours fixes derrière le ruban.

   Elles ne portent aucune donnée — c'est de la profondeur, pas une mesure —
   donc elles ne glissent pas avec le pas, n'ont pas de fenêtres et restent
   dans la couleur des filets. Ce sont elles, et non les barres, qui portent
   les châteaux d'eau, les antennes et les couronnements : au-dessus d'une
   barre, le moindre de ces objets mentirait sur la hauteur, qui est la
   valeur. Ici, rien à mentir.

   La masse monte vers le loin — vers la gauche, où la rue s'élève : le fond
   file en diagonale comme le sol, et le tirage garde par-dessus le découpage
   irrégulier. Sans cette file, les barres se tiennent sur du vide. Avec
   elle, le ruban est une rue. */
function skyline(w, solY, top) {
  ctx.globalAlpha = NIGHT ? 0.55 : 0.8;
  ctx.fillStyle = C.rule;
  const unit = 13, room = (Math.min(solY(0), solY(w)) - top) * 0.46;
  for (let i = 0, n = Math.ceil(w / unit); i <= n; i++) {
    const x = i * unit;
    const rampe = room * 0.42 * (1 - x / w);
    const hh = 9 + rampe + (hash(i, 5, 11) % 100) / 100 * room * 0.62;
    const bw = unit - 3, y = solY(x) - hh;
    ctx.fillRect(x, y, bw, hh);
    const k = hash(i, 7, 3) % 5;
    if (k === 0) {
      ctx.fillRect(x + Math.round(bw * 0.4), y - 7, 1, 7);
    } else if (k === 1) {
      ctx.fillRect(x + 1, y - 4, Math.round(bw * 0.5), 4);
    } else if (k === 2) {
      ctx.fillRect(x + Math.round(bw * 0.2), y - 3, Math.round(bw * 0.6), 3);
    }
  }
  ctx.globalAlpha = 1;
}

/* La pente de la rue.

   La pente fait l'oblique : le sol n'est plus horizontal, il part en haut à
   gauche et descend vers le bas à droite. Le loin est donc à gauche, le près
   à droite, et la file se lit comme une rue vue de biais plutôt que comme
   une façade de face.

   C'est une projection oblique et non une perspective : la pente est
   constante et l'échelle des hauteurs ne change pas d'un bout à l'autre de
   la file. Une barre deux fois plus haute qu'une autre fait deux fois sa
   hauteur en pixels où qu'elle soit — ce qu'un point de fuite aurait cassé.

   0,045, soit deux degrés et demi : de quoi lire la rue, pas de quoi faire
   plonger le ruban. Une vraie direction dix heures vers quatre heures ferait
   trente degrés, et la rue descendrait de plus que la hauteur du cadre. */
const PENTE = 0.045;

/* Les hauteurs glissent vers leur nouvelle valeur, comme les chiffres des
   KPI : un changement de secteur ou de mesure se voit pousser. */
let SHOWN = null, TICKING = false;
function draw() {
  const w = cv.clientWidth, h = cv.clientHeight;
  ctx.clearRect(0, 0, w, h);
  const target = series();
  const tn = target.vals.map(v => v / (target.max || 1));
  if (!SHOWN || CALM) { SHOWN = { n: tn.slice(), v: target.vals.slice() }; }
  let moving = false;
  for (let i = 0; i < N; i++) {
    SHOWN.n[i] += (tn[i] - SHOWN.n[i]) * 0.16;
    SHOWN.v[i] += (target.vals[i] - SHOWN.v[i]) * 0.16;
    if (Math.abs(tn[i] - SHOWN.n[i]) > 0.002) { moving = true; }
    else { SHOWN.n[i] = tn[i]; SHOWN.v[i] = target.vals[i]; }
  }
  if (moving && !TICKING && !(NIGHT && !CALM)) {
    TICKING = true;
    requestAnimationFrame(() => { TICKING = false; draw(); });
  }
  const vals = SHOWN.n, max = 1;
  const pitch = w / N;
  /* La profondeur est retirée de la face : face plus joue font la largeur
     qu'avait le rectangle plat. */
  /* Les 24 h tiennent sur la largeur : la rue se serre, l'immeuble garde
     sa carrure. À 0,58 la face tombait à huit pixels et perdait ses vitres. */
  const bw = Math.max(2, Math.min(pitch * 0.8, 30) - DEPTH_X);
  /* `top` laisse passer le titre posé en surimpression ; l'oblique prend
     six pixels de plus en bas, où la file descend avec ses libellés. */
  const base = h - 40, top = 32 + HEAD;
  const nx = w / 2;
  const solY = px => base + (px - nx) * PENTE;
  /* Une seule échelle pour toute la file, celle du point le plus haut du
     sol : deux échelles dans un histogramme font un histogramme faux. */
  const dispo = Math.min(solY(0), solY(w)) - top;
  skyline(w, solY, top);
  /* La rue : un filet le long du sol, qui dit la pente. */
  ctx.strokeStyle = C.rule;
  ctx.lineWidth = 1;
  ctx.globalAlpha = 0.6;
  ctx.beginPath();
  ctx.moveTo(0, solY(0)); ctx.lineTo(w, solY(w));
  ctx.stroke();
  ctx.globalAlpha = 1;
  ctx.textAlign = "center";
  const scale = META.cycles.hour.scales[S.measure];
  const iMax = target.vals.indexOf(target.max),
        iMin = target.vals.indexOf(Math.min(...target.vals));
  EXTREME = { [iMax]: X_HIGH, [iMin]: X_LOW };

  /* Du fond vers l'avant : à gauche c'est le loin, et les barres proches —
     à droite — recouvrent les lointaines. */
  for (let idx = 0; idx < N; idx++) {
    const x = (idx + 0.5) * pitch;
    const by = solY(x);
    const bh = Math.max(2, vals[idx] / max * dispo);
    /* Pleine opacité : plus de profondeur à simuler par l'effacement, et
       à 0,95 l'horizon transparaissait sous les façades. */
    // L'heure choisie reste pleine, les autres s'effacent.
    const off = S.hour != null && idx !== S.hour;
    ctx.globalAlpha = off ? 0.3 : 1;
    paintBar(x - bw / 2, by, bw, bh, idx, false);
    HITS[idx] = { x0: x - bw / 2 - 2, x1: x + bw / 2 + DEPTH_X + 2, top: by - bh, bot: by };
    /* Une graduation sur deux : à onze pixels de corps, vingt-quatre
       nombres se touchent. */
    if (idx % 2 === 0 || idx === S.hour) {
      ctx.globalAlpha = 0.9;
      ctx.fillStyle = idx === S.hour ? C.ink : C.dim;
      ctx.font = (idx === S.hour ? "600 " : "") + "11px system-ui, sans-serif";
      ctx.fillText(META.cycles.hour.short[idx], x, by + 16);
    }
    /* Le maximum et le minimum portent leur valeur au-dessus du toit, dans
       la teinte de leur façade, éclaircie la nuit pour se lire sur le noir. */
    if (idx === iMax || idx === iMin || idx === S.hour) {
      const m = matiere(idx, false);
      ctx.globalAlpha = off ? 0.45 : 1;
      ctx.fillStyle = EXTREME[idx] ? hsl(m.h, m.s + 24, NIGHT ? 66 : 34) : C.ink;
      ctx.font = "600 12px system-ui, sans-serif";
      const v = SHOWN.v[idx] * scale;
      ctx.fillText(S.measure === "revenue" ? "$" + FR(v) : FR(v),
                   x + DEPTH_X / 2, by - bh + DEPTH_Y - 6);
    }
  }
  ctx.globalAlpha = 1;
}
</script>
"""

# ---------------------------------------------------------------------------
# Composant 4 — les flux entre arrondissements
# ---------------------------------------------------------------------------
_FLOWS = r"""
<style>
  .turn { animation: blink 0.9s steps(1, end) infinite; }
  @keyframes blink { 0% { opacity: 1; } 50% { opacity: 0; } }
  @media (prefers-reduced-motion: reduce) { .turn { animation: none; opacity: 0.85; } }
  /* Le sélecteur du sens, sous le ruban, entre « Départ » et « Arrivée » :
     deux touches de baladeur dans un logement creux. La touche prise est
     enfoncée (ombre intérieure, teinte plus sombre), l'autre est en relief.
     On voit les deux choix et celui qui est pris, sans texte. */
  #sens { position: absolute; left: 50%; bottom: 2px; transform: translateX(-50%);
          display: flex; gap: 2px; padding: 2px; height: 24px; border-radius: 12px;
          background: linear-gradient(#dcd8d2, #e8e5e0);
          box-shadow: inset 0 1px 2.5px rgba(40,30,20,0.28), 0 1px 0 rgba(255,255,255,0.8); }
  #sens[hidden] { display: none; }
  #sens button { display: flex; align-items: center; justify-content: center;
                 width: 30px; height: 100%; padding: 0; border: 0; border-radius: 10px;
                 cursor: pointer; color: #8a8692;
                 background: linear-gradient(#ffffff, #ebe8e3);
                 box-shadow: 0 1px 1.5px rgba(40,30,20,0.3), 0 0 0 0.5px rgba(40,30,20,0.12),
                             inset 0 1px 0 #ffffff;
                 transition: box-shadow .12s, background .12s, transform .12s; }
  #sens button:hover { color: #4a4656; }
  #sens button:active { transform: translateY(0.5px); }
  #sens button[aria-checked="true"] {
    cursor: default; color: #fbfaf8; transform: translateY(0.5px);
    background: linear-gradient(#9c98a3, #b1aeb7);
    box-shadow: inset 0 1.5px 3px rgba(30,24,40,0.45), inset 0 -1px 0 rgba(255,255,255,0.25); }
  #sens.night { background: linear-gradient(#0c0b0a, #171513);
                box-shadow: inset 0 1px 3px rgba(0,0,0,0.8), 0 1px 0 rgba(255,255,255,0.06); }
  #sens.night button { color: #8d8996; background: linear-gradient(#3b3836, #2b2826);
                       box-shadow: 0 1px 1.5px rgba(0,0,0,0.6), inset 0 1px 0 rgba(255,255,255,0.1); }
  #sens.night button:hover { color: #d8d4e0; }
  #sens.night button[aria-checked="true"] {
    color: #f2eff6; background: linear-gradient(#55515b, #625e68);
    box-shadow: inset 0 1.5px 3px rgba(0,0,0,0.65), inset 0 -1px 0 rgba(255,255,255,0.08); }
  #sens button:focus-visible { outline: 2px solid #6f6a78; outline-offset: 1px; }
  #sens svg { width: 15px; height: 15px; }
</style>
<svg id="svg" style="position:absolute; inset:0; width:100%; height:100%;"></svg>
<div id="sens" role="radiogroup" aria-label="Sens des courses" hidden></div>
<script>
const SVG = document.getElementById("svg");
const NS = "http://www.w3.org/2000/svg";
const NIGHT = CFG.mode === "dark";
/* Les flux internes à un secteur sont écartés : ils ne décrivent aucun
   déplacement à cette échelle, et le plus gros d'entre eux écraserait tout
   le reste en un seul ruban. Le bloc parle des liaisons. */
let NODES = null, LINKS = null;
/* Le secteur choisi, et celui qu'on survole. Choisir un secteur allume son
   feu arrière à gauche et les phares de ses destinations à droite : le
   départ est l'arrière du taxi, l'arrivée son avant. Le survol fait battre
   un clignotant sur le secteur qu'on s'apprête à choisir. */
/* Le secteur choisi est ZONE, commun à tout le dashboard (voir le socle). */
let HOVER = null, uid = 0;

/* Les couleurs des optiques. Le fond et l'encre viennent du thème. */
const LAMP = NIGHT
  ? { node: "#3d3b38", tail: "#e23b27", front: "#fff2d4", mid: "#b0503f",
      end: "#fff2d4", tailInk: "#f6b2a0", headInk: "#fff2d4", rest: "#8b8794",
      turn: "#ffa62b" }
  : { node: "#d6d2cb", tail: "#c42128", front: "#bebfc6", mid: "#c58f97",
      end: "#aeb0ba", tailInk: "#8e2216", headInk: C.ink, rest: "#8d8880",
      turn: "#f08c00" };
function boot() {
  layout();
  window.addEventListener("resize", () => { layout(); });
  /* La carte parle sur le canal commun : `hover` pour le clignotant. Le
     choix, `zone`, est reçu par le socle, qui appelle onZone. */
  channel.addEventListener("message", e => {
    const m = e.data;
    if (m && m.type === "hover") { hover(m.zone || null, true); }
  });
}

/* Figé sur la période entière : chaque liaison porte la moyenne de ses
   vingt-quatre heures, en courses par heure. */
function flowRows() {
  const h = S.hour;
  return META.flows.hour.filter(f => f.s !== f.t)
    .map(f => ({ ...f, avg: h == null ? f.v.reduce((a, b) => a + b, 0) / f.v.length
                                      : f.v[h] }));
}

function layout() {
  const rows = flowRows();
  const total = {};
  for (const f of rows) {
    const sum = f.avg;
    total["s" + f.s] = (total["s" + f.s] || 0) + sum;
    total["t" + f.t] = (total["t" + f.t] || 0) + sum;
  }
  const left = META.areas.filter(b => total["s" + b]);
  const right = META.areas.filter(b => total["t" + b]);
  const w = SVG.clientWidth, h = SVG.clientHeight;
  const pad = 14, gap = 11, nodeW = 11;
  /* Le titre est en surimpression : les nœuds commencent sous lui, sinon le
     plus haut des deux côtés passe derrière le texte. */
  const padTop = pad + HEAD;
  // De la place sous les colonnes pour « Départ », « Arrivée » et le bouton.
  const padBot = pad + LEGH + 16;
  const place = (list, side) => {
    const sum = list.reduce((a, b) => a + total[side + b], 0) || 1;
    /* Le plancher de 8 px est pris sur le budget, pas ajouté par-dessus :
       ajouté, il faisait déborder la colonne en bas dès que le bloc
       raccourcit, et le dernier nœud sortait du cadre. */
    const usable = Math.max(0, h - padTop - padBot - gap * (list.length - 1)
                               - 8 * list.length);
    let y = padTop;
    const out = {};
    for (const b of list) {
      const hh = 8 + (total[side + b] / sum) * usable;
      out[b] = { y0: y, y1: y + hh, h: hh };
      y += hh + gap;
    }
    return out;
  };
  NODES = { left: place(left, "s"), right: place(right, "t"),
            w: w, h: h, nodeW: nodeW, pad: pad };
  LINKS = rows;
  /* Chaque ruban garde sa place sur le bord du nœud : l'ordre est figé,
     donc rien ne se croise en cours de route. */
  const cursor = {};
  LINKS.sort((a, b) => META.areas.indexOf(a.t) - META.areas.indexOf(b.t));
  for (const l of LINKS) {
    l.so = cursor["s" + l.s] = (cursor["s" + l.s] || 0);
    l.to = cursor["t" + l.t] = (cursor["t" + l.t] || 0);
    cursor["s" + l.s] += l.avg;
    cursor["t" + l.t] += l.avg;
  }
  for (const l of LINKS) {
    l.sTotal = cursor["s" + l.s];
    l.tTotal = cursor["t" + l.t];
  }
  draw();
}

function hex(b) { return META.areaColors[b] || C.dim; }

function el(tag, attrs, parent) {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs) { e.setAttribute(k, attrs[k]); }
  if (parent) { parent.appendChild(e); }
  return e;
}
function grad(defs, stops, x1, x2) {
  const id = "g" + (uid++);
  const g = el("linearGradient", { id, gradientUnits: "userSpaceOnUse",
                                   x1, y1: 0, x2, y2: 0 }, defs);
  for (const [o, c, a] of stops) {
    el("stop", { offset: o, "stop-color": c, "stop-opacity": a }, g);
  }
  return "url(#" + id + ")";
}
function blurF(defs, sd) {
  const id = "f" + (uid++);
  const f = el("filter", { id, x: "-60%", y: "-60%", width: "220%",
                           height: "220%" }, defs);
  el("feGaussianBlur", { stdDeviation: sd }, f);
  return "url(#" + id + ")";
}

function geom(l) {
  const a = NODES.left[l.s], b = NODES.right[l.t];
  if (!a || !b) { return null; }
  const x0 = NODES.pad + NODES.nodeW, x1 = NODES.w - NODES.pad - NODES.nodeW;
  const sw = Math.max(0.6, (l.avg / l.sTotal) * a.h);
  const ay = a.y0 + (l.so / l.sTotal) * a.h + sw / 2;
  const by = b.y0 + (l.to / l.tTotal) * b.h
           + Math.max(0.6, (l.avg / l.tTotal) * b.h) / 2;
  const mx = (x0 + x1) / 2;
  return { sw, d: "M" + x0 + "," + ay + "C" + mx + "," + ay + " "
                  + mx + "," + by + " " + x1 + "," + by };
}

function tip(p, l) {
  p.onmousemove = e => tipAt(e.clientX, e.clientY,
    "<b>" + l.s + " → " + l.t + "</b><br>" + FR(l.avg) + " courses par heure");
  p.onmouseleave = () => tipAt(0, 0, null);
}

/* Une optique. La nuit, un verre qui brille. Le jour, un simple dégradé en
   travers du bloc, dont les couleurs sont relevées sur la photo d'un vrai feu
   arrière et d'un vrai phare, sans leurs noirs. */
const GLASS = {
  rear: [[0, "#b43031"], [0.3, "#c42128"], [0.55, "#c64450"],
         [0.7, "#edebf2"], [0.82, "#edebf2"], [0.92, "#c33135"],
         [1, "#b43031"]],
  front: [[0, "#a8a7a7"], [0.2, "#bebfc6"], [0.45, "#f1efea"],
          [0.62, "#fbfbfe"], [0.82, "#cecbcb"], [1, "#a8a7a7"]],
};
function lampBody(g, x, y, w, h, rear) {
  if (NIGHT) {
    el("rect", { x, y, width: w, height: h, rx: 2,
                 fill: rear ? LAMP.tail : LAMP.front }, g);
    el("rect", { x: x + 2, y: y + 1.5, width: 2, height: Math.max(0, h - 3),
                 rx: 1, fill: "#ffffff", opacity: rear ? 0.3 : 0.7 }, g);
    return;
  }
  const id = "v" + (uid++);
  const gr = el("linearGradient", { id, x1: 0, y1: 0, x2: 1, y2: 0 }, g);
  for (const [o, c] of GLASS[rear ? "rear" : "front"]) {
    el("stop", { offset: o, "stop-color": c }, gr);
  }
  el("rect", { x, y, width: w, height: h, rx: 2, fill: "url(#" + id + ")" }, g);
}

function draw() {
  if (!NODES) { return; }
  SVG.innerHTML = "";
  const nodeW = NODES.nodeW;
  const x0 = NODES.pad, x1 = NODES.w - NODES.pad - nodeW;
  const defs = el("defs", {}, SVG);
  const blur = blurF(defs, 5), soft = blurF(defs, 3);

  /* Ce que chaque destination reçoit du départ choisi : son phare brille
     d'autant plus. */
  const recv = {};
  let rmax = 0;
  /* Le sens regardé : les départs de ZONE, ou ses arrivées. */
  const IN = S.dir === "in";
  const mine = l => ZONE && (IN ? l.t === ZONE : l.s === ZONE) && l.s !== l.t;
  for (const l of LINKS) {
    if (mine(l)) { const o = IN ? l.s : l.t; recv[o] = l.avg; rmax = Math.max(rmax, l.avg); }
  }
  const pow = n => recv[n] ? 0.3 + 0.7 * recv[n] / rmax : 0;

  /* Les autres liaisons au fond. Sans choix, c'est la vue de base : chaque
     liaison à la couleur de son départ. */
  const rest = el("g", {}, SVG);
  for (const l of LINKS) {
    if (mine(l)) { continue; }
    const p = geom(l);
    if (!p) { continue; }
    tip(el("path", { d: p.d, fill: "none", stroke: ZONE ? LAMP.rest : hex(l.s),
                     "stroke-width": p.sw,
                     "stroke-opacity": ZONE ? 0.064 : 0.34 }, rest), l);
  }

  /* Les courses du secteur choisi deviennent des traînées : rouge au
     départ, blanc à l'arrivée, avec un halo aux deux bouts seulement. */
  let chosen = null;
  if (ZONE) {
    const trail = grad(defs, [["0", LAMP.tail, 0.95], ["0.5", LAMP.mid, 0.45],
                              ["1", LAMP.end, 0.95]], x0 + nodeW, x1);
    const halo = grad(defs, [["0", LAMP.tail, 1], ["0.22", LAMP.tail, 0],
                             ["0.78", LAMP.front, 0], ["1", LAMP.end, 1]],
                      x0 + nodeW, x1);
    const g = el("g", NIGHT ? { style: "mix-blend-mode:screen" } : {}, SVG);
    chosen = g;
    const hg = el("g", { filter: soft, opacity: NIGHT ? 0.75 : 0.35,
                         "pointer-events": "none" }, g);
    for (const l of LINKS) {
      if (!mine(l)) { continue; }
      const p = geom(l);
      if (!p) { continue; }
      el("path", { d: p.d, fill: "none", stroke: halo,
                   "stroke-width": p.sw + Math.min(8, p.sw) }, hg);
      tip(el("path", { d: p.d, fill: "none", stroke: trail,
                       "stroke-width": p.sw,
                       "stroke-opacity": NIGHT ? 0.8 : 0.7 }, g), l);
    }
  }

  const lights = el("g", NIGHT ? { style: "mix-blend-mode:screen",
                                   "pointer-events": "none" }
                               : { "pointer-events": "none" }, SVG);
  /* Le clignotant se glisse sous les blocs et les noms. */
  const hovAt = el("g", { "pointer-events": "none" }, SVG);
  const top = el("g", {}, SVG);
  const names = [];
  for (const side of ["left", "right"]) {
    const rear = side === "left", x = rear ? x0 : x1;
    for (const name of Object.keys(NODES[side])) {
      const n = NODES[side][name];
      const self = name === ZONE ? 1 : 0;
      const k = rear ? (IN ? pow(name) : self) : (IN ? self : pow(name));
      if (k > 0) {
        el("rect", { x: x - 3, y: n.y0 - 3, width: nodeW + 6, height: n.h + 6,
                     rx: 4, fill: rear ? LAMP.tail : LAMP.front,
                     filter: blur,
                     opacity: (NIGHT ? (rear ? 0.8 : 0.6) : 0.35) * k }, lights);
        lampBody(top, x, n.y0, nodeW, n.h, rear);
      } else {
        /* Un secteur qui n'est pas dans le choix n'est pas une lampe : un
           bloc neutre. */
        el("rect", { x, y: n.y0, width: nodeW, height: n.h, rx: 1.5,
                     fill: ZONE ? LAMP.node : hex(name) }, top);
      }
      /* Un nœud trop court ne peut pas porter son libellé en son milieu
         sans mordre sur le voisin : il le pose au-dessus de son arête. */
      const label = el("text", { x: rear ? x + nodeW + 7 : x - 7,
                   y: n.h < 15 ? n.y0 - 3 : n.y0 + n.h / 2 + 4,
                   "text-anchor": rear ? "start" : "end", "font-size": 11,
                   "font-weight": k > 0 ? 600 : 400,
                   fill: k > 0 ? (rear ? LAMP.tailInk : LAMP.headInk)
                               : (ZONE ? C.dim : C.ink),
                   /* Contour de la couleur du fond : le libellé passe
                      au-dessus des rubans sans rien masquer. */
                   stroke: C.bg, "stroke-width": 3, "paint-order": "stroke",
                   "pointer-events": "none" }, top);
      label.textContent = name;
      names.push({ name, rear, label });
      const hit = el("rect", { x: rear ? x : x - 110, y: n.y0 - 2,
                               width: nodeW + 110,
                               height: Math.max(n.h, 14) + 4,
                               fill: "transparent", style: "cursor:pointer" }, top);
      hit.onmouseenter = () => hover(name);
      hit.onmouseleave = () => hover(null);
      hit.onclick = () => pick(name === ZONE ? null : name);
    }
  }
  /* Sous chaque colonne, ce qu'elle représente. */
  for (const [side, word] of [["left", "Départ"], ["right", "Arrivée"]]) {
    const bot = Math.max(...Object.values(NODES[side]).map(n => n.y1));
    const t = el("text", { x: side === "left" ? x0 : x1 + nodeW, y: bot + 12,
                           "text-anchor": side === "left" ? "start" : "end",
                           "font-size": 9, fill: C.dim, "pointer-events": "none" }, top);
    t.textContent = word;
  }
  /* Les halos du clignotant passent au-dessus des blocs. */
  const lampAt = el("g", { "pointer-events": "none" }, SVG);
  NODES.c = { hovAt, lampAt, soft, x0, x1, names,
              fade: [rest, lights, chosen].filter(Boolean) };
  drawHover();
}

/* Les gris de Manhattan se perdent sur le noir : la nuit, le ruban survolé
   est éclairci. */
function vivid(b) {
  const c = hex(b);
  if (!NIGHT || !/^#[0-9a-f]{6}$/i.test(c)) { return c; }
  return "rgb(" + [1, 3, 5].map(i => {
    const v = parseInt(c.slice(i, i + 2), 16);
    return Math.round(v + (255 - v) * 0.4);
  }).join(",") + ")";
}

/* Le clignotant : tout le reste s'efface, les courses du secteur survolé
   passent en pleine couleur, et un halo orange bat aux deux bouts de chaque
   ruban et autour des blocs concernés. */
function drawHover() {
  const c = NODES && NODES.c;
  if (!c) { return; }
  c.hovAt.innerHTML = "";
  c.lampAt.innerHTML = "";
  const live = HOVER && HOVER !== ZONE && NODES.left[HOVER];
  // Le clignotant reste discret : la zone choisie se lit encore dessous.
  for (const g of c.fade) { g.style.opacity = live ? 0.75 : ""; }
  for (const n of c.names) {
    const lit = live && (n.rear ? n.name === HOVER
      : LINKS.some(l => l.s === HOVER && l.t === n.name));
    n.label.style.opacity = live && !lit ? 0.35 : "";
    n.label.style.fontWeight = live && lit ? 700 : "";
    n.label.style.fill = live && lit ? C.ink : "";
  }
  if (!live) { return; }
  const nodeW = NODES.nodeW;
  const off = el("g", {}, c.hovAt);
  const on = el("g", { class: "turn",
                       style: NIGHT ? "mix-blend-mode:screen" : "" }, c.hovAt);
  const ends = grad(c.hovAt, [["0", LAMP.turn, 1], ["0.08", LAMP.turn, 0],
                              ["0.92", LAMP.turn, 0], ["1", LAMP.turn, 1]],
                    c.x0 + nodeW, c.x1);
  const glow = el("g", { filter: c.soft, opacity: NIGHT ? 0.28 : 0.24 }, on);
  const dest = [];
  for (const l of LINKS) {
    if (l.s !== HOVER) { continue; }
    const p = geom(l);
    if (!p) { continue; }
    dest.push(l.t);
    el("path", { d: p.d, fill: "none", stroke: vivid(l.s),
                 "stroke-width": Math.max(1, p.sw * 0.5),
                 "stroke-opacity": 0.55 }, off);
    el("path", { d: p.d, fill: "none", stroke: ends,
                 "stroke-width": p.sw * 1.15 }, glow);
  }
  const lamps = el("g", { class: "turn" }, c.lampAt);
  const ring = (n, x) => el("rect", {
    x: x - 2, y: n.y0 - 2, width: nodeW + 4, height: n.h + 4, rx: 3,
    fill: LAMP.turn, filter: c.soft, opacity: NIGHT ? 0.33 : 0.28 }, lamps);
  ring(NODES.left[HOVER], c.x0);
  for (const t of dest) { if (NODES.right[t]) { ring(NODES.right[t], c.x1); } }
}

/* Le bouton du sens : une flèche qui s'ouvre en trois pour les départs,
   trois qui se rejoignent pour les arrivées. Absent sans zone choisie. */
const SENS = document.getElementById("sens");
SENS.classList.toggle("night", NIGHT);
const ARROW = 'fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"';
const tip3 = y => '<path ' + ARROW + ' d="M17.6 ' + (y - 2.2) + 'L21 ' + y + 'L17.6 ' + (y + 2.2) + '"/>';
const SENS_ICON = {
  out: '<path ' + ARROW + ' d="M2 12H6C12 12 13 3.5 20 3.5M6 12H20M6 12C12 12 13 20.5 20 20.5"/>'
       + tip3(3.5) + tip3(12) + tip3(20.5),
  in: '<path ' + ARROW + ' d="M3 4C9 4 10 12 15 12M3 12H21M3 20C9 20 10 12 15 12"/>' + tip3(12),
};
function paintSens() {
  SENS.hidden = !ZONE;
  if (!ZONE) { return; }
  const cur = S.dir === "in" ? "in" : "out";
  SENS.innerHTML = ["out", "in"].map(d => {
    const t = d === "out" ? "Départs de " + ZONE : "Arrivées à " + ZONE;
    return '<button type="button" role="radio" data-d="' + d + '" aria-checked="' + (d === cur)
      + '" title="' + t + '" aria-label="' + t + '"><svg viewBox="0 0 24 24" aria-hidden="true">'
      + SENS_ICON[d] + "</svg></button>";
  }).join("");
}
SENS.onclick = e => {
  const b = e.target.closest("button");
  if (b && b.dataset.d !== (S.dir || "out")) { channel.postMessage({ type: "dir", dir: b.dataset.d }); }
};

/* `quiet` : l'ordre vient du canal, on ne le renvoie pas. */
function hover(name, quiet) {
  if (name === HOVER) { return; }
  HOVER = name;
  /* Sans secteur choisi, le survol montre déjà les optiques du choix : feu
     arrière et phares. Le clignotant reste pour un second secteur survolé
     quand un premier est choisi. */
  if (!ZONE) {
    if (HOVER && NODES && NODES.left[HOVER]) {
      ZONE = HOVER;
      try { draw(); } finally { ZONE = null; }
    } else { draw(); }
  } else { drawHover(); }
  if (!quiet) { channel.postMessage({ type: "hover", zone: name }); }
}
function pick(name) { setZone(name); }
function onZone() { HOVER = null; draw(); paintSens(); }

/* Une heure choisie ailleurs : les rubans prennent les courses de cette
   heure. */
let HOUR_SEEN = null, DIR_SEEN = "out";
function onState() {
  if (NODES && (S.hour ?? null) !== HOUR_SEEN) { HOUR_SEEN = S.hour ?? null; layout(); }
  else if (NODES && (S.dir || "out") !== DIR_SEEN) { draw(); }
  DIR_SEEN = S.dir || "out";
  paintSens();
}
</script>
"""
