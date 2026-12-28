"""Colours. Method colours match the figure of notebook 15 and never change meaning."""

PAPER = "#F7F4EE"
BOARD = "#EFEADF"         # the chip under the cores
LINE = "#DDD6C7"
INK = "#1F2937"
MUTED = "#5B6472"
BLUE = "#0072B2"          # the hop-aware loop, everywhere

METHOD = {
    "hop-aware loop": BLUE,
    "loop without distances": "#7FB8DA",
    "KaHyPar hyper, best of 5": "#D55E00",
    "KaHyPar hyper": "#D55E00",
    "KaHyPar layout, best of 5": "#E69F00",
    "overlap paper style": "#009E73",
    "EdgeMap style": "#999999",
    "simple rule": "#BBBBBB",
}
OTHER_METHOD = "#8A8F98"

# core load: one blue scale, light to dark
LOAD = ("#E8F1F7", "#6FAAD0")

# neuron layers: a colour and a shape together, so that colour is never the only difference
LAYERS = ("#6D3FA0", "#C93C6B", "#A65E00", "#1F7A55")
SHAPES = ("circle", "square", "diamond")
