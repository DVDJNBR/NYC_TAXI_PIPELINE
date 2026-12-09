"""Le dashboard — une page, une horloge, cinq blocs qui répondent ensemble.

Ce n'est pas une page de graphiques posés côte à côte : c'est une seule
machine. Un cycle tourne — la journée, la semaine ou l'année type — et tout
ce qui est affiché se recompose au même pas. Les trajets, le ruban, les flux
et les cadrans montrent la même heure de la même journée, sinon ils ne
disent rien.

Deux colonnes, et les commandes sous la carte :

    ┌───────────────┬───────────────────────────────┐
    │ d'où l'on     │ carte des flux de taxis       │
    │ part, où l'on │                               │
    │ arrive        ├───────────────────────────────┤
    │               │ zone · mesure · 24 h · lecture│
    ├───────────────┼───────────────────────────────┤
    │ cadrans       │ ruban qui défile              │
    └───────────────┴───────────────────────────────┘

Les deux panneaux-menus sont sous la carte et au-dessus du ruban : ils
commandent ce qu'on voit des deux côtés, et la zone choisie filtre tout.

Ce qui situe vient d'abord, et ce qui résume ensuite : on arrive sur la
ville avant d'arriver sur ses nombres. Le ruban est en bas parce que c'est
lui qu'on lit en dernier, une fois qu'on sait où l'on est.

Streamlit ne connaît pas les grilles : `st.columns` prend des poids, et
l'empilement vertical vient de l'ordre d'écriture. Chaque bande est donc une
rangée de colonnes, et les hauteurs sont fixées en pixels pour que deux
blocs voisins s'alignent.

Chaque bloc porte son titre à l'intérieur de son iframe, en surimpression.
Un titre posé par Streamlit au-dessus du bloc ajouterait une marge propre à
chaque bloc, et les deux colonnes cesseraient de s'aligner.

Tout ce qui bouge est dans nyc_live : cinq iframes qui se parlent par
BroadcastChannel, sans réveiller Python.
"""

import streamlit as st

import nyc_live

# Hauteurs des trois bandes, en pixels. Les composants vivent dans des
# iframes de taille fixe : sans ces valeurs, deux blocs voisins ne s'alignent
# pas.
# La bande des plans porte les deux dessins qui situent : les échanges entre
# secteurs et le temps de trajet qui les sépare.
# La bande des cadrans porte l'habitacle : le volant des passagers en haut, le
# compteur de vitesse et le taximètre en bas. Deux cases empilées et non côte
# à côte — chacune prend ainsi toute la largeur de la colonne. Sa hauteur est
# celle du ruban d'à côté, qui la partage : c'est lui qui la fixe, pas les
# cases.
# 262 et non 236 : le volant mesure 96 px de jante, et le titre comme le
# sous-titre en prennent treize chacun. À 236 les deux rangs valaient 114 px
# et la jante était rognée. Le ruban prend les vingt-six pixels de plus sans
# rien y perdre — il n'a pas de hauteur propre, il s'étire.
H_PLANS = 440
H_CONTROLS = nyc_live.CONTROLS_H
H_CADRANS = 262


def render():
    if not nyc_live.available():
        st.info(
            "Les agrégats du dashboard sont absents. Les construire :\n\n"
            "```\npython scripts/H_build_geo.py\n"
            "python scripts/J_build_cycles.py\n```"
        )
        return

    # Plus de légende des secteurs sur ces deux blocs : les deux écrivent
    # eux-mêmes le nom de chaque secteur, le Sankey sur ses nœuds et les
    # bandes aux deux bouts de chaque ligne. Une légende qui répète ce qui
    # est déjà écrit à côté prend trois lignes de hauteur pour rien.
    #
    # Les échanges à gauche, la carte à droite : on lit d'abord quels
    # secteurs s'échangent les courses, puis combien de temps il faut pour
    # aller de l'un à l'autre. La carte garde la plus grande part — c'est
    # elle qui porte la géographie, et les échanges tiennent dans une
    # colonne étroite.
    #
    # La carte reste, mais elle a changé de sujet. Elle dessinait les flux
    # de zone à zone, ce que le Sankey d'à côté dit déjà et dit mieux : deux
    # blocs qui montrent la même chose font croire à deux mesures. Elle
    # porte maintenant le temps de trajet, qui n'était nulle part et qu'elle
    # seule peut montrer en géographie.
    # La clé sert au CSS de nyc_theme : cette bande prend la hauteur
    # d'écran que les autres laissent, H_PLANS n'est que la valeur de départ.
    # Deux colonnes. À gauche ce qui se lit d'un coup d'œil : les échanges
    # entre secteurs, puis les cadrans. À droite la carte, les deux
    # panneaux-menus juste dessous, puis le ruban, qui descend jusqu'au bas
    # des cadrans. Les panneaux sont sous la carte et au-dessus du ruban :
    # ils commandent les deux.
    #
    # Les clés servent au CSS de nyc_theme : le Sankey et la carte prennent
    # la hauteur d'écran que les autres blocs laissent, H_PLANS n'est que la
    # valeur de départ.
    left, right = st.columns([9, 11], gap="medium")
    with left:
        with st.container(key="dash_plans"):
            nyc_live.flows(
                height=H_PLANS,
                title="Courses par heure entre secteurs",
            )
        nyc_live.kpis(height=H_CADRANS)
    with right:
        with st.container(key="dash_map"):
            nyc_live.taxi_city(
                height=H_PLANS - H_CONTROLS - 16,
                title="Dispersion des courses à travers New York",
                legend=True,
            )
        nyc_live.controls(height=H_CONTROLS)
        nyc_live.profile(
            height=H_CADRANS,
            # Ce titre ne vit qu'une image : le composant le réécrit dès
            # son premier état, avec la mesure allumée. Il reste ici parce
            # qu'un titre vide fait retirer la barre de titre, et le dessin
            # monterait alors de huit pixels avant de redescendre.
            title="Courses par heure",
        )
