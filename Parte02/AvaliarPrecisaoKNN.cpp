#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <array>
#include <map>
#include <cmath>
#include <algorithm>
#include <random>
#include <opencv2/opencv.hpp>

using namespace std;
using namespace cv;

// Mantido conforme original, caso queira reutilizar a lógica de extração no futuro
vector<string> ImagensPaths = {
	"Imagens/IMG_20230504_090659.bmp",
	"Imagens/IMG_20230504_090748.bmp",
	"Imagens/IMG_20230504_090851.bmp",
	"Imagens/IMG_20230504_090854.bmp",
	"Imagens/IMG_20230504_090900.bmp",
	"Imagens/IMG_20230504_090908.bmp",
	"Imagens/IMG_20230504_091023.bmp",
	"Imagens/IMG_20230504_091027.bmp",
	"Imagens/IMG_20230504_091033.bmp",
	"Imagens/IMG_20230504_091037.bmp",
	"Imagens/IMG_20230504_091116.bmp",
	"Imagens/IMG_20230504_091121.bmp",
	"Imagens/IMG_20230504_091129.bmp",
	"Imagens/IMG_20230504_091133.bmp",
	"Imagens/IMG_20230504_091140.bmp",
	"Imagens/IMG_20230504_091235.bmp",
	"Imagens/IMG_20230504_091238.bmp",
	"Imagens/IMG_20230504_091241.bmp",
	"Imagens/IMG_20230504_091243.bmp",
	"Imagens/IMG_20230504_091321.bmp",
	"Imagens/IMG_20230504_091322.bmp",
	"Imagens/IMG_20230504_091325.bmp",
	"Imagens/IMG_20230504_091328.bmp",
	"Imagens/IMG_20230504_091331.bmp",
	"Imagens/IMG_20230504_091412.bmp",
	"Imagens/IMG_20230504_091414.bmp",
	"Imagens/IMG_20230504_091416.bmp",
	"Imagens/IMG_20230504_091421.bmp",
	"Imagens/IMG_20230504_091423.bmp",
	"Imagens/IMG_20230504_091425.bmp",
	"Imagens/IMG_20230504_091459.bmp",
	"Imagens/IMG_20230504_091501.bmp",
	"Imagens/IMG_20230504_091503.bmp",
	"Imagens/IMG_20230504_091505.bmp",
	"Imagens/IMG_20230504_091510.bmp"
};

struct FolhaDetectada {
	vector<Point> borda;
	Rect bbox;
	int qtdePixels = 0;
	array<double, 7> hu = {};
	array<double, 7> huLog = {};
	double circularidade = 0.0;
};

// Estrutura para representar uma linha do dataset
struct DataSample {
	array<double, 8> features; // 7 momentos Hu + 1 circularidade
	string label;
};

int Max(int a, int b) { return (a > b) ? a : b; }
int Min(int a, int b) { return (a < b) ? a : b; }

// ==================== CLASSE DE ANÁLISE (INTOCADA) ====================
class AnalisarImagem {
public:
	Mat AbrirPreProcessar(string Filename);
	Mat ExpansaoMorfologiaMatematica(Mat ImagemBase);
	Mat ErosaoMorfologiaMatematica(Mat ImagemBase);
	Mat ExpansaoMorfologiaMatematicaAdjacente(Mat ImagemBase);
	Mat ErosaoMorfologiaMatematicaAdjacente(Mat ImagemBase);
	Mat DenoiseMorfologiaMatematica(Mat ImagemBase, int Passos);
	Mat DiferencaImagens(Mat ImagemBase, Mat ImagemDiff);
	FolhaDetectada SeguirFronteiras(Mat& ImagemBase);
	void CalcularMomentosHu(FolhaDetectada& folha);
};

Mat AnalisarImagem::AbrirPreProcessar(string Filename) {
	Mat ImagemOriginal = imread(Filename, IMREAD_GRAYSCALE);
	if (ImagemOriginal.empty()) {
		cerr << "Imagem \"" << Filename << "\" não foi aberta" << endl;
		return Mat::zeros(Size(1, 1), CV_8UC1);
	}
	int Wid = ImagemOriginal.cols;
	int Hei = ImagemOriginal.rows;
	float Sum = 0.0f;
	for (int Lin = 0; Lin < Hei; Lin++)
		for (int Col = 0; Col < Wid; Col++)
			Sum += (float)ImagemOriginal.at<uchar>(Lin, Col);
	Sum = Sum / (Wid * Hei);
	int Limiar = (int)Sum;
	for (int Lin = 0; Lin < Hei; Lin++)
		for (int Col = 0; Col < Wid; Col++)
			ImagemOriginal.at<uchar>(Lin, Col) = (ImagemOriginal.at<uchar>(Lin, Col) <= Limiar) ? 255 : 0;
	return ImagemOriginal;
}

Mat AnalisarImagem::ExpansaoMorfologiaMatematica(Mat ImagemBase) {
	int Wid = ImagemBase.cols;
	int Hei = ImagemBase.rows;
	int KernelSize = 3;
	int Ko = KernelSize / 2;
	Mat Retorno = Mat::zeros(Size(Wid, Hei), CV_8UC1);
	for (int Lin = 0; Lin < Hei; Lin++)
		for (int Col = 0; Col < Wid; Col++) {
			uchar Maxi = 0;
			for (int KLin = Max(0, Lin - Ko); KLin < Min(Hei, Lin + Ko + 1); KLin++)
				for (int KCol = Max(0, Col - Ko); KCol < Min(Wid, Col + Ko + 1); KCol++)
					if (ImagemBase.at<uchar>(KLin, KCol) > Maxi)
						Maxi = ImagemBase.at<uchar>(KLin, KCol);
			Retorno.at<uchar>(Lin, Col) = Maxi;
		}
	return Retorno;
}

Mat AnalisarImagem::ErosaoMorfologiaMatematica(Mat ImagemBase) {
	int Wid = ImagemBase.cols;
	int Hei = ImagemBase.rows;
	int KernelSize = 3;
	int Ko = KernelSize / 2;
	Mat Retorno = Mat::zeros(Size(Wid, Hei), CV_8UC1);
	for (int Lin = 0; Lin < Hei; Lin++)
		for (int Col = 0; Col < Wid; Col++) {
			uchar Mini = 255;
			for (int KLin = Max(0, Lin - Ko); KLin < Min(Hei, Lin + Ko + 1); KLin++)
				for (int KCol = Max(0, Col - Ko); KCol < Min(Wid, Col + Ko + 1); KCol++)
					if (ImagemBase.at<uchar>(KLin, KCol) < Mini)
						Mini = ImagemBase.at<uchar>(KLin, KCol);
			Retorno.at<uchar>(Lin, Col) = Mini;
		}
	return Retorno;
}

Mat AnalisarImagem::ExpansaoMorfologiaMatematicaAdjacente(Mat ImagemBase) {
	int Wid = ImagemBase.cols;
	int Hei = ImagemBase.rows;
	Mat Retorno = Mat::zeros(Size(Wid, Hei), CV_8UC1);
	for (int Lin = 1; Lin < Hei - 1; Lin++)
		for (int Col = 1; Col < Wid - 1; Col++) {
			uchar Maxi = 0;
			if (Maxi < ImagemBase.at<uchar>(Lin, Col)) Maxi = ImagemBase.at<uchar>(Lin, Col);
			if (Maxi < ImagemBase.at<uchar>(Lin - 1, Col)) Maxi = ImagemBase.at<uchar>(Lin - 1, Col);
			if (Maxi < ImagemBase.at<uchar>(Lin, Col - 1)) Maxi = ImagemBase.at<uchar>(Lin, Col - 1);
			if (Maxi < ImagemBase.at<uchar>(Lin + 1, Col)) Maxi = ImagemBase.at<uchar>(Lin + 1, Col);
			if (Maxi < ImagemBase.at<uchar>(Lin, Col + 1)) Maxi = ImagemBase.at<uchar>(Lin, Col + 1);
			Retorno.at<uchar>(Lin, Col) = Maxi;
		}
	return Retorno;
}

Mat AnalisarImagem::ErosaoMorfologiaMatematicaAdjacente(Mat ImagemBase) {
	int Wid = ImagemBase.cols;
	int Hei = ImagemBase.rows;
	Mat Retorno = Mat::zeros(Size(Wid, Hei), CV_8UC1);
	for (int Lin = 1; Lin < Hei - 1; Lin++)
		for (int Col = 1; Col < Wid - 1; Col++) {
			uchar Mini = 255;
			if (Mini > ImagemBase.at<uchar>(Lin, Col)) Mini = ImagemBase.at<uchar>(Lin, Col);
			if (Mini > ImagemBase.at<uchar>(Lin - 1, Col)) Mini = ImagemBase.at<uchar>(Lin - 1, Col);
			if (Mini > ImagemBase.at<uchar>(Lin, Col - 1)) Mini = ImagemBase.at<uchar>(Lin, Col - 1);
			if (Mini > ImagemBase.at<uchar>(Lin + 1, Col)) Mini = ImagemBase.at<uchar>(Lin + 1, Col);
			if (Mini > ImagemBase.at<uchar>(Lin, Col + 1)) Mini = ImagemBase.at<uchar>(Lin, Col + 1);
			Retorno.at<uchar>(Lin, Col) = Mini;
		}
	return Retorno;
}

Mat AnalisarImagem::DenoiseMorfologiaMatematica(Mat ImagemBase, int Passos) {
	for (int i = 0; i < Passos; i++) ImagemBase = ExpansaoMorfologiaMatematica(ImagemBase);
	for (int i = 0; i < Passos; i++) {
		ImagemBase = ErosaoMorfologiaMatematica(ImagemBase);
		ImagemBase = ErosaoMorfologiaMatematica(ImagemBase);
	}
	for (int i = 0; i < Passos; i++) ImagemBase = ExpansaoMorfologiaMatematica(ImagemBase);
	return ImagemBase;
}

Mat AnalisarImagem::DiferencaImagens(Mat ImagemBase, Mat ImagemDiff) {
	int Wid = ImagemBase.cols;
	int Hei = ImagemBase.rows;
	Mat Retorno = Mat::zeros(Size(Wid, Hei), CV_8UC3);
	for (int Lin = 0; Lin < Hei; Lin++)
		for (int Col = 0; Col < Wid; Col++)
			if (ImagemBase.at<uchar>(Lin, Col) != ImagemDiff.at<uchar>(Lin, Col))
				Retorno.at<Vec3b>(Lin, Col) = Vec3b(0, 0, 255);
	return Retorno;
}

FolhaDetectada AnalisarImagem::SeguirFronteiras(Mat& ImagemBase) {
	int Wid = ImagemBase.cols;
	int Hei = ImagemBase.rows;
	const vector<int> deslocaX = {-1, -1,  0,  1,  1,  1,  0, -1};
	const vector<int> deslocaY = { 0, -1, -1, -1,  0,  1,  1,  1};
	while (true) {
		vector<int> b0 = {0, 0};
		vector<int> c0 = {0, 0};
		bool encontrou = false;
		for (int Lin = 0; Lin < Hei && !encontrou; Lin++)
			for (int Col = 0; Col < Wid; Col++)
				if (ImagemBase.at<Vec3b>(Lin, Col) == Vec3b(0, 0, 255)) {
					b0 = {Lin, Col};
					c0 = {Lin, Col - 1};
					encontrou = true;
					break;
				}
		if (!encontrou) return FolhaDetectada{};
		vector<int> b = b0;
		vector<int> c = c0;
		int looppoint = 0;
		int loopbreak = 0;
		bool pixelIsolado = false;
		FolhaDetectada folha;
		do {
			for (int i = looppoint; ; i++) {
				loopbreak += 1;
				if (i >= 8) i = 0;
				c = {b[0] + deslocaY[i], b[1] + deslocaX[i]};
				bool dentro = (c[0] >= 0 && c[0] < Hei && c[1] >= 0 && c[1] < Wid);
				if (dentro && (ImagemBase.at<Vec3b>(c[0], c[1]) == Vec3b(0, 0, 255) || (c[0] == b0[0] && c[1] == b0[1]))) {
					looppoint = (i + 7) % 8;
					break;
				}
				if (loopbreak >= 16) {
					ImagemBase.at<Vec3b>(b[0], b[1]) = Vec3b(255, 0, 0);
					pixelIsolado = true;
					break;
				}
			}
			if (pixelIsolado) break;
			loopbreak = 0;
			vector<int> copiab = {b[0], b[1]};
			b = {c[0], c[1]};
			c = {copiab[0] + deslocaY[looppoint], copiab[1] + deslocaX[looppoint]};
			vector<int> vetorBC = {c[0] - b[0], c[1] - b[1]};
			for (int j = 0; j < 8; j++)
				if (vetorBC[0] == deslocaY[j] && vetorBC[1] == deslocaX[j]) {
					looppoint = (j + 7) % 8;
					break;
				}
			folha.borda.push_back(Point(copiab[1], copiab[0]));
			folha.qtdePixels += 1;
			ImagemBase.at<Vec3b>(copiab[0], copiab[1]) = Vec3b(255, 0, 0);
		} while ((b[0] != b0[0]) || (b[1] != b0[1]));
		if (pixelIsolado || folha.qtdePixels < 300) continue;
		folha.bbox = boundingRect(folha.borda);
		return folha;
	}
}

void AnalisarImagem::CalcularMomentosHu(FolhaDetectada& folha) {
	if (folha.borda.empty() || folha.bbox.width <= 0 || folha.bbox.height <= 0) return;
	Mat mask = Mat::zeros(folha.bbox.size(), CV_8UC1);
	vector<Point> bordaLocal;
	bordaLocal.reserve(folha.borda.size());
	for (const Point& p : folha.borda)
		bordaLocal.push_back(Point(p.x - folha.bbox.x, p.y - folha.bbox.y));
	vector<vector<Point>> contornos = {bordaLocal};
	drawContours(mask, contornos, 0, Scalar(255), FILLED);
	Moments m = moments(mask, true);
	HuMoments(m, folha.hu.data());
	for (int i = 0; i < 7; i++) {
		if (folha.hu[i] != 0.0)
			folha.huLog[i] = -copysign(1.0, folha.hu[i]) * log10(abs(folha.hu[i]));
		else
			folha.huLog[i] = 0.0;
	}
}

// ==================== FUNÇÕES DE AVALIAÇÃO DO DATASET ====================

// Carrega o dataset com tratamento robusto de erros
vector<DataSample> carregarDataset(const string& filename) {
	vector<DataSample> dataset;
	ifstream csv(filename);
	if (!csv.is_open()) {
		cerr << "Erro fatal: Não foi possível abrir " << filename << endl;
		exit(1);
	}

	string linha;
	if (!getline(csv, linha)) {
		cerr << "Erro: Dataset vazio." << endl;
		exit(1);
	}

	while (getline(csv, linha)) {
		if (linha.empty()) continue;
		if (linha.back() == '\r') linha.pop_back();
		if (linha.empty()) continue;

		stringstream ss(linha);
		ss.imbue(std::locale("C")); // Força ponto como separador decimal

		string campo;
		DataSample sample;
		bool linhaValida = true;

		for (int i = 0; i < 8; i++) {
			if (!getline(ss, campo, ',')) { // Mude para ';' se seu CSV usar ponto e vírgula
				linhaValida = false;
				break;
			}

			// Limpeza de espaços e aspas
			size_t start = campo.find_first_not_of(" \t\r\n\"");
			size_t end = campo.find_last_not_of(" \t\r\n\"");
			if (start == string::npos) {
				linhaValida = false;
				break;
			}
			campo = campo.substr(start, end - start + 1);

			try {
				sample.features[i] = stod(campo);
			} catch (...) {
				// Se houver vírgula decimal (ex: 0,5), tenta substituir por ponto
				replace(campo.begin(), campo.end(), ',', '.');
				try {
					sample.features[i] = stod(campo);
				} catch (...) {
					cerr << "Aviso: Falha ao converter '" << campo << "' na linha: " << linha << endl;
					linhaValida = false;
					break;
				}
			}
		}

		if (!linhaValida) continue;

		getline(ss, sample.label);
		
		// Limpeza da label (CORREÇÃO AQUI: declarando size_t novamente)
		size_t start_lbl = sample.label.find_first_not_of(" \t\r\n\"");
		size_t end_lbl = sample.label.find_last_not_of(" \t\r\n\"");
		
		if (start_lbl != string::npos) {
			sample.label = sample.label.substr(start_lbl, end_lbl - start_lbl + 1);
		} else {
			sample.label = "Desconhecida";
		}

		dataset.push_back(sample);
	}
	csv.close();
	return dataset;
}

// Realiza a divisão estratificada 80/20
void dividirEstratificado(const vector<DataSample>& dataset, vector<DataSample>& trainSet, vector<DataSample>& testSet) {
	// 1. Agrupar por classe
	map<string, vector<DataSample>> grupos;
	for (const auto& sample : dataset) {
		grupos[sample.label].push_back(sample);
	}

	// 2. Embaralhar e dividir cada grupo
	std::random_device rd;
	std::mt19937 g(rd());

	for (auto& par : grupos) {
		auto& amostras = par.second;
		std::shuffle(amostras.begin(), amostras.end(), g);

		// Garante pelo menos 1 amostra no treino se a classe tiver dados, 
		// e o resto vai para o teste (arredondamento para 80%)
		int total = amostras.size();
		int trainCount = max(1, (int)round(total * 0.8));
		
		// Se a classe tiver apenas 1 amostra, ela vai toda para o treino (não há como testar essa classe específica)
		if (total == 1) {
			trainSet.push_back(amostras[0]);
			continue;
		}

		trainSet.insert(trainSet.end(), amostras.begin(), amostras.begin() + trainCount);
		testSet.insert(testSet.end(), amostras.begin() + trainCount, amostras.end());
	}

	// 3. Embaralhar os conjuntos finais para evitar agrupamento por classe durante o treino
	std::shuffle(trainSet.begin(), trainSet.end(), g);
	std::shuffle(testSet.begin(), testSet.end(), g);
}

// Função de predição KNN
string predizerKNN(const DataSample& teste, const vector<DataSample>& treino, int K) {
	vector<pair<double, string>> distancias;
	distancias.reserve(treino.size());

	for (const auto& t : treino) {
		double dist = 0.0;
		for (int i = 0; i < 8; i++) {
			double d = teste.features[i] - t.features[i];
			dist += d * d;
		}
		distancias.push_back({sqrt(dist), t.label});
	}

	// Ordena por distância crescente
	sort(distancias.begin(), distancias.end());

	int kEfetivo = min(K, (int)distancias.size());
	map<string, int> votos;

	for (int i = 0; i < kEfetivo; i++) {
		votos[distancias[i].second]++;
	}

	string melhorClasse = "";
	int maxVotos = -1;

	for (const auto& par : votos) {
		if (par.second > maxVotos) {
			maxVotos = par.second;
			melhorClasse = par.first;
		}
	}

	return melhorClasse;
}

// ==================== MAIN PARA AVALIAÇÃO 80/20 ====================
int main() {
	cout << "==================================================" << endl;
	cout << " AVALIACAO DO MODELO KNN (DIVISAO ESTRATIFICADA)  " << endl;
	cout << "==================================================" << endl;

	// 1. Carregar dados
	vector<DataSample> dataset = carregarDataset("dataset.csv");
	cout << "Total de amostras carregadas: " << dataset.size() << endl;

	if (dataset.size() < 5) {
		cerr << "Erro: Dataset muito pequeno para divisao 80/20." << endl;
		return 1;
	}

	// 2. Dividir estratificado
	vector<DataSample> trainSet, testSet;
	dividirEstratificado(dataset, trainSet, testSet);

	cout << "\nDistribuicao dos dados:" << endl;
	cout << "  - Treino (80%): " << trainSet.size() << " amostras" << endl;
	cout << "  - Teste  (20%): " << testSet.size() << " amostras" << endl;

	// 3. Avaliar o conjunto de teste
	int acertos = 0;
	int K = 5; // Número de vizinhos

	cout << "\nIniciando classificacao do conjunto de teste (K=" << K << ")..." << endl;
	
	// Opcional: Mostrar progresso
	for (size_t i = 0; i < testSet.size(); i++) {
		const auto& teste = testSet[i];
		string predicao = predizerKNN(teste, trainSet, K);

		if (predicao == teste.label) {
			acertos++;
		} else {
			// Descomente a linha abaixo para ver quais o modelo errou
			// cout << "  ERRO: Esperado '" << teste.label << "', Previsto '" << predicao << "'" << endl;
		}
	}

	// 4. Calcular e exibir precisão
	double precisao = (static_cast<double>(acertos) / testSet.size()) * 100.0;

	cout << "\n==================================================" << endl;
	cout << " RESULTADO FINAL " << endl;
	cout << "==================================================" << endl;
	cout << "Acertos: " << acertos << " de " << testSet.size() << endl;
	cout << "PRECISAO (ACURACIA): " << fixed << setprecision(2) << precisao << "%" << endl;
	cout << "==================================================" << endl;

	return 0;
}
