# Trabalho de Processamento de Imagens Digitais - Parte 02

Implementação da segunda parte do trabalho de PID em C++, utilizando a segmentação da Parte 01 para extrair **Bounding Box** e **Momentos de Hu** de cada folha, gerar um dataset rotulado manualmente (`dataset.csv`) e realizar a classificação das espécies com **KNN**.

Alunos:
- Ellen Christini Schreiber Brzozoski
- Lóra Leonarda Lívero Lavaqui
- João Vitor da Silva

## Objetivos

- Extrair a fronteira, a Bounding Box e os 7 Momentos de Hu de cada folha detectada.
- Construir manualmente um dataset com o rótulo da espécie de cada folha.
- Padronizar os descritores e classificar as folhas utilizando KNN.
- Avaliar o desempenho para diferentes valores de K e apresentar a acurácia e a matriz de confusão.
- Responder se os descritores usados permitem identificar as espécies por meio da classificação.

## Espécies Analisadas (6 classes)

1. `Folhado`
2. `Araca`
3. `Quaresmeira`
4. `Pessegueiro`
5. `Coleus`
6. `Uva_do_mato`

---

## O que foi implementado em `parte2.cpp`

1. **Extração de Fronteira e Bounding Box (`SeguirFronteiras`):**
   - Mantém a mesma limiarização pela média global (`AbrirPreProcessar`), filtragem morfológica (`DenoiseMorfologiaMatematica(img, 5)`) e borda por erosão adjacente (`ErosaoMorfologiaMatematicaAdjacente` + `DiferencaImagens`).
   - O seguidor de fronteiras retorna a estrutura `FolhaDetectada` com os pontos da borda (`vector<Point>`), a quantidade de pixels e a bounding box (`cv::Rect`).

2. **Momentos de Hu (`CalcularMomentosHu`):**
   - Para cada folha válida (`qtdePixels >= 300`), gera uma máscara binária isolada do tamanho da bounding box preenchendo apenas o contorno daquela folha (`drawContours` com `FILLED`), evitando interferência de folhas vizinhas próximas.
   - Calcula os 7 Momentos de Hu (`cv::moments` + `cv::HuMoments`) e aplica transformação logarítmica preservando o sinal (`-copysign(1.0, h) * log10(abs(h))`).

3. **Rotulagem Manual e Dataset (`ExecutarRotulagem`):**
   - Percorre as 35 imagens (`0` a `34`), destacando uma folha por vez na janela para rotulagem pelas teclas `1` a `6` (`0` ignora ruídos, `ESC`/`Q` sai).
   - Possui retomada automática: imagens já registradas em `dataset.csv` são puladas em execuções seguintes.
   - Formato do `dataset.csv`:
     ```text
     img_idx,imagem,folha_id,bbox_x,bbox_y,bbox_w,bbox_h,hulog0,hulog1,hulog2,hulog3,hulog4,hulog5,hulog6,classe
     ```

4. **Classificador KNN e Avaliação (`AvaliarKNN` e `ClassificarKNN`):**
   - Padronização **Z-score** (`NormalizadorZScore`) ajustada exclusivamente sobre os dados de treino de cada fold.
   - KNN com distância Euclidiana, votação majoritária e desempate pela menor soma de distâncias.
   - Avaliação automática para `K = 1, 3, 5, 7, 9` usando **Leave-One-Image-Out** (sem vazamento entre folhas da mesma foto) e **Leave-One-Out**, exibindo a acurácia por espécie e a **Matriz de Confusão 6×6**.

---

## Estrutura do projeto

```text
Parte02/
├── parte2.cpp
├── compile_parte2.sh
├── parte2
├── dataset.csv
├── README_PARTE2.md
└── Imagens/
```

---

## Como Compilar e Executar

### Pré-requisitos (Linux)
```bash
sudo apt install libopencv-dev g++ pkg-config
```

### Compilação
```bash
bash compile_parte2.sh
```

### Execução

**Menu interativo:**
```bash
./parte2
```

**Ou diretamente por linha de comando:**

- **Visualizar BBox e Momentos de Hu de uma imagem (0 a 34):**
  ```bash
  ./parte2 --ver 0
  ```
- **Rotular folhas manualmente e gerar/continuar `dataset.csv`:**
  ```bash
  ./parte2 --rotular
  ```
- **Avaliar o KNN no `dataset.csv` (acurácia e matriz de confusão):**
  ```bash
  ./parte2 --avaliar
  ```
- **Classificar visualmente uma imagem (ex.: imagem `0` com `K = 3`):**
  ```bash
  ./parte2 --classificar 0 3
  ```

## Fluxo de uso recomendado

1. Compile o programa.
2. Execute `./parte2 --rotular` para rotular as folhas manualmente.
3. Use as teclas `1` a `6` para associar uma folha a uma espécie; use `0` para ignorar ruídos e `ESC` ou `Q` para sair.
4. Repita a execução da rotulagem conforme necessário. O programa pula imagens cujos índices já existem em `dataset.csv`.
5. Execute `./parte2 --avaliar` para comparar os valores de K e obter a matriz de confusão.
6. Execute `./parte2 --classificar 0 3` para visualizar as classificações de uma imagem.

## Formato do dataset

Cada linha de `dataset.csv` representa uma folha rotulada:

```text
img_idx,imagem,folha_id,bbox_x,bbox_y,bbox_w,bbox_h,
hulog0,hulog1,hulog2,hulog3,hulog4,hulog5,hulog6,classe
```

Os sete valores `hulog` são os Momentos de Hu transformados em escala logarítmica. O campo `classe` contém uma das seis espécies analisadas.
