
datasets = [
    "ISC_EHB_DepthPhases",
    "Iquique",
    "MNIST",
    "Meier2019JGR",
    "Music",
    "NEIC",
    "OBS",
    "OBST2024",
    "PNW",
    "Yelp",
    "agnews-mxbai-1024-euclidean",
    "arxiv-nomic-768-normalized",
    "astro1m",
    "audio",
    "bigann",
    "ccnews-nomic-768-normalized",
    "celeba-resnet-2048-cosine",
    "cifar",
    "coco-nomic-768-normalized",
    "deep",
    "ethz",
    "geofon",
    "glove",
    "glove-200-cosine",
    "gooaq-distilroberta-768-normalized",
    "imageNet",
    "imagenet-align-640-normalized",
    "imagenet-clip-512-normalized",
    "instancegm",
    "laion-clip-512-normalized",
    "landmark-dino-768-cosine",
    "landmark-nomic-768-normalized",
    "lastfm",
    "lendb",
    "llama-128-ip",
    "millionSong",
    "movielens",
    "netflix",
    "notre",
    "nuswide",
    "nytimes",
    "random",
    "sald1m",
    "seismic1m",
    "sift",
    "siftsmall",
    "space1V",
    "stead",
    "sun",
    "text-to-image",
    "txed",
    "ukbench",
    "uqv",
    "vcseis",
    "word2vec",
    "yahoo-minilm-384-normalized",
    "yahoomusic",
    "yandex-200-cosine",
    "yi-128-ip",
]

from data_loader import *

infos=[]

for dataset in datasets:
    xb, xq, gt = load_for_faiss(dataset)
    infos.append((dataset, gt.shape[0]))

print(infos)

