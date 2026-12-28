tmp='/usr/bin/time -v taskset --cpu-list [cpu]-[cpu] python run_vspq.py --dataset [dataset] --bytes [bytes] --two_stage --k_factor 2 5 10 20 50 100 &> logs/[dataset]_vspq_[bytes].logs'

dataset_infos=['lendb', 'text-to-image', 'llama-128-ip', 'deep', 'simplewiki-openai-3072-normalized', 'yi-128-ip', 'PNW', 'notre', 'landmark-nomic-768-normalized', 'Music', 'audio', 'instancegm', 'yandex-200-cosine', 'OBS', 'random', 'netflix', 'laion-clip-512-normalized', 'imageNet', 'NEIC', 'imagenet-clip-512-normalized', 'gooaq-distilroberta-768-normalized', 'landmark-dino-768-cosine', 'ukbench', 'nuswide', 'gist', 'word2vec', 'coco-nomic-768-normalized', 'space1V', 'celeba-resnet-2048-cosine', 'sun', 'yahoomusic', 'bigann', 'cifar', 'nytimes', 'movielens', 'MNIST', 'OBST2024', 'sift', 'uqv', 'txed', 'seismic1m', 'imagenet-align-640-normalized', 'geofon', 'vcseis', 'sald1m', 'millionSong', 'Meier2019JGR', 'ISC_EHB_DepthPhases', 'arxiv-nomic-768-normalized', 'agnews-mxbai-1024-euclidean', 'yahoo-minilm-384-normalized', 'glove', 'stead', 'ethz', 'Iquique']

cnt=-1

def get_cpu(cpu):
    cpu=cpu+1
    if cpu in [2,7,37,71]:
        cpu=cpu+1
    return cpu

for bytes in [32, 64]:
    for dataset in dataset_infos:
        cmd=tmp.replace('[dataset]',dataset)
        cmd=cmd.replace('[bytes]',str(bytes))
        cnt=get_cpu(cnt)
        cmd=cmd.replace('[cpu]',str(cnt))
        print(cmd,end=' & ')
    print('echo 1')