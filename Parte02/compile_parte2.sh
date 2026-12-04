#!/bin/bash

set -e

echo "Compilando Parte 2..."

if ! command -v pkg-config >/dev/null 2>&1; then
    echo "Erro: pkg-config nao encontrado."
    exit 1
fi

if ! pkg-config --exists opencv4; then
    echo "Erro: OpenCV 4 nao encontrado."
    echo "Instale com: sudo apt install libopencv-dev g++ pkg-config"
    exit 1
fi

g++ -Wall parte2.cpp -O2 -o parte2 $(pkg-config --cflags --libs opencv4)
g++ -Wall CriarDataset.cpp -O2 -o CriarDataset $(pkg-config --cflags --libs opencv4)
g++ -Wall Classificar.cpp -O2 -o Classificar $(pkg-config --cflags --libs opencv4)
g++ -Wall AvaliarPrecisaoKNN.cpp -O2 -o AvaliarPrecisaoKNN $(pkg-config --cflags --libs opencv4)

echo "Compilado com sucesso!"
echo "Execute com:"
echo "  ./Classificar <path>             Classifica todas as folhas da imagem"
echo "  ./AvaliarPrecisaoKNN            Extratifica 80/20 e calcula precisão"

