// Libs
#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <array>
#include <set>
#include <map>
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <opencv2/opencv.hpp>

using namespace std;
using namespace cv;

// Paths de todas as imagens (mesmos do trabalho 1)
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

// Estrutura que representa cada folha extraída (Passo 1 + Passo 2)
struct FolhaDetectada
{
	vector<Point> borda;
	Rect bbox;
	int qtdePixels = 0;
	array<double, 7> hu = {};
	array<double, 7> huLog = {};
};

// Funções auxiliares
int Max(int a, int b)
{
	return (a > b) ? a : b;
}

int Min(int a, int b)
{
	return (a < b) ? a : b;
}

// -----------------------------
// CLASSE DE ANALISE
// -----------------------------
class AnalisarImagem
{
	public:
		Mat AbrirPreProcessar(string Filename);
		Mat ExpansaoMorfologiaMatematica(Mat ImagemBase);
		Mat ErosaoMorfologiaMatematica(Mat ImagemBase);
		Mat ExpansaoMorfologiaMatematicaAdjacente(Mat ImagemBase);
		Mat ErosaoMorfologiaMatematicaAdjacente(Mat ImagemBase);
		Mat DenoiseMorfologiaMatematica(Mat ImagemBase, int Passos);
		Mat DiferencaImagens(Mat ImagemBase, Mat ImagemDiff);

		// Passo 1: Seguir fronteira retornando pontos e bounding box da folha
		FolhaDetectada SeguirFronteiras(Mat& ImagemBase);

		// Passo 2: Calcular os 7 Momentos de Hu
		void CalcularMomentosHu(FolhaDetectada& folha);
};

// -----------------------------
// IMPLEMENTAÇÃO DOS MÉTODOS
// -----------------------------
Mat AnalisarImagem::AbrirPreProcessar(string Filename)
{
	Mat ImagemOriginal = imread(Filename, IMREAD_GRAYSCALE);

	if (ImagemOriginal.empty())
	{
		cerr << "Imagem \"" << Filename << "\" não foi aberta" << endl;
		return Mat::zeros(Size(1, 1), CV_8UC1);
	}

	int Wid = ImagemOriginal.cols;
	int Hei = ImagemOriginal.rows;
	float Sum = 0.0f;

	for (int Lin = 0; Lin < Hei; Lin++)
	{
		for (int Col = 0; Col < Wid; Col++)
		{
			Sum += (float)ImagemOriginal.at<uchar>(Lin, Col);
		}
	}
	Sum = Sum / (Wid * Hei);

	int Limiar = (int)Sum;
	for (int Lin = 0; Lin < Hei; Lin++)
	{
		for (int Col = 0; Col < Wid; Col++)
		{
			if (ImagemOriginal.at<uchar>(Lin, Col) <= Limiar)
			{
				ImagemOriginal.at<uchar>(Lin, Col) = 255;
			}
			else
			{
				ImagemOriginal.at<uchar>(Lin, Col) = 0;
			}
		}
	}
	return ImagemOriginal;
}

Mat AnalisarImagem::ExpansaoMorfologiaMatematica(Mat ImagemBase)
{
	int Wid = ImagemBase.cols;
	int Hei = ImagemBase.rows;
	int KernelSize = 3;
	int Ko = KernelSize / 2;
	Mat Retorno = Mat::zeros(Size(Wid, Hei), CV_8UC1);

	for (int Lin = 0; Lin < Hei; Lin++)
	{
		for (int Col = 0; Col < Wid; Col++)
		{
			uchar Maxi = 0;
			for (int KLin = Max(0, Lin - Ko); KLin < Min(Hei, Lin + Ko + 1); KLin++)
			{
				for (int KCol = Max(0, Col - Ko); KCol < Min(Wid, Col + Ko + 1); KCol++)
				{
					if (ImagemBase.at<uchar>(KLin, KCol) > Maxi)
					{
						Maxi = ImagemBase.at<uchar>(KLin, KCol);
					}
				}
			}
			Retorno.at<uchar>(Lin, Col) = Maxi;
		}
	}
	return Retorno;
}

Mat AnalisarImagem::ErosaoMorfologiaMatematica(Mat ImagemBase)
{
	int Wid = ImagemBase.cols;
	int Hei = ImagemBase.rows;
	int KernelSize = 3;
	int Ko = KernelSize / 2;
	Mat Retorno = Mat::zeros(Size(Wid, Hei), CV_8UC1);

	for (int Lin = 0; Lin < Hei; Lin++)
	{
		for (int Col = 0; Col < Wid; Col++)
		{
			uchar Mini = 255;
			for (int KLin = Max(0, Lin - Ko); KLin < Min(Hei, Lin + Ko + 1); KLin++)
			{
				for (int KCol = Max(0, Col - Ko); KCol < Min(Wid, Col + Ko + 1); KCol++)
				{
					if (ImagemBase.at<uchar>(KLin, KCol) < Mini)
					{
						Mini = ImagemBase.at<uchar>(KLin, KCol);
					}
				}
			}
			Retorno.at<uchar>(Lin, Col) = Mini;
		}
	}
	return Retorno;
}

Mat AnalisarImagem::ExpansaoMorfologiaMatematicaAdjacente(Mat ImagemBase)
{
	int Wid = ImagemBase.cols;
	int Hei = ImagemBase.rows;
	Mat Retorno = Mat::zeros(Size(Wid, Hei), CV_8UC1);

	for (int Lin = 1; Lin < Hei - 1; Lin++)
	{
		for (int Col = 1; Col < Wid - 1; Col++)
		{
			uchar Maxi = 0;
			if (Maxi < ImagemBase.at<uchar>(Lin, Col)) { Maxi = ImagemBase.at<uchar>(Lin, Col); }
			if (Maxi < ImagemBase.at<uchar>(Lin - 1, Col)) { Maxi = ImagemBase.at<uchar>(Lin - 1, Col); }
			if (Maxi < ImagemBase.at<uchar>(Lin, Col - 1)) { Maxi = ImagemBase.at<uchar>(Lin, Col - 1); }
			if (Maxi < ImagemBase.at<uchar>(Lin + 1, Col)) { Maxi = ImagemBase.at<uchar>(Lin + 1, Col); }
			if (Maxi < ImagemBase.at<uchar>(Lin, Col + 1)) { Maxi = ImagemBase.at<uchar>(Lin, Col + 1); }
			Retorno.at<uchar>(Lin, Col) = Maxi;
		}
	}
	return Retorno;
}

Mat AnalisarImagem::ErosaoMorfologiaMatematicaAdjacente(Mat ImagemBase)
{
	int Wid = ImagemBase.cols;
	int Hei = ImagemBase.rows;
	Mat Retorno = Mat::zeros(Size(Wid, Hei), CV_8UC1);

	for (int Lin = 1; Lin < Hei - 1; Lin++)
	{
		for (int Col = 1; Col < Wid - 1; Col++)
		{
			uchar Mini = 255;
			if (Mini > ImagemBase.at<uchar>(Lin, Col)) { Mini = ImagemBase.at<uchar>(Lin, Col); }
			if (Mini > ImagemBase.at<uchar>(Lin - 1, Col)) { Mini = ImagemBase.at<uchar>(Lin - 1, Col); }
			if (Mini > ImagemBase.at<uchar>(Lin, Col - 1)) { Mini = ImagemBase.at<uchar>(Lin, Col - 1); }
			if (Mini > ImagemBase.at<uchar>(Lin + 1, Col)) { Mini = ImagemBase.at<uchar>(Lin + 1, Col); }
			if (Mini > ImagemBase.at<uchar>(Lin, Col + 1)) { Mini = ImagemBase.at<uchar>(Lin, Col + 1); }
			Retorno.at<uchar>(Lin, Col) = Mini;
		}
	}
	return Retorno;
}

Mat AnalisarImagem::DenoiseMorfologiaMatematica(Mat ImagemBase, int Passos)
{
	// Fechamento + abertura
	for (int i = 0; i < Passos; i++)
	{
		ImagemBase = ExpansaoMorfologiaMatematica(ImagemBase);
	}
	for (int i = 0; i < Passos; i++)
	{
		ImagemBase = ErosaoMorfologiaMatematica(ImagemBase);
		ImagemBase = ErosaoMorfologiaMatematica(ImagemBase);
	}
	for (int i = 0; i < Passos; i++)
	{
		ImagemBase = ExpansaoMorfologiaMatematica(ImagemBase);
	}
	return ImagemBase;
}

Mat AnalisarImagem::DiferencaImagens(Mat ImagemBase, Mat ImagemDiff)
{
	int Wid = ImagemBase.cols;
	int Hei = ImagemBase.rows;
	Mat Retorno = Mat::zeros(Size(Wid, Hei), CV_8UC3);

	for (int Lin = 0; Lin < Hei; Lin++)
	{
		for (int Col = 0; Col < Wid; Col++)
		{
			if (ImagemBase.at<uchar>(Lin, Col) != ImagemDiff.at<uchar>(Lin, Col))
			{
				Retorno.at<Vec3b>(Lin, Col) = Vec3b(0, 0, 255);
			}
		}
	}
	return Retorno;
}

FolhaDetectada AnalisarImagem::SeguirFronteiras(Mat& ImagemBase)
{
	int Wid = ImagemBase.cols;
	int Hei = ImagemBase.rows;

	// Sentido horário começando pela esquerda
	const vector<int> deslocaX = {-1, -1,  0,  1,  1,  1,  0, -1};
	const vector<int> deslocaY = { 0, -1, -1, -1,  0,  1,  1,  1};

	while (true)
	{
		vector<int> b0 = {0, 0};
		vector<int> c0 = {0, 0};
		bool encontrou = false;

		// b0 é o ponto vermelho mais superior e mais à esquerda
		for (int Lin = 0; Lin < Hei && !encontrou; Lin++)
		{
			for (int Col = 0; Col < Wid; Col++)
			{
				if (ImagemBase.at<Vec3b>(Lin, Col) == Vec3b(0, 0, 255))
				{
					b0 = {Lin, Col};
					c0 = {Lin, Col - 1};
					encontrou = true;
					break;
				}
			}
		}

		if (!encontrou)
		{
			return FolhaDetectada{};
		}

		vector<int> b = b0;
		vector<int> c = c0;
		int looppoint = 0;
		int loopbreak = 0;
		bool pixelIsolado = false;

		FolhaDetectada folha;

		do
		{
			for (int i = looppoint; ; i++)
			{
				loopbreak += 1;
				if (i >= 8) { i = 0; }

				c = {b[0] + deslocaY[i], b[1] + deslocaX[i]};

				bool dentro = (c[0] >= 0 && c[0] < Hei && c[1] >= 0 && c[1] < Wid);
				if (dentro && (ImagemBase.at<Vec3b>(c[0], c[1]) == Vec3b(0, 0, 255) || (c[0] == b0[0] && c[1] == b0[1])))
				{
					looppoint = (i + 7) % 8;
					break;
				}

				if (loopbreak >= 16)
				{
					ImagemBase.at<Vec3b>(b[0], b[1]) = Vec3b(255, 0, 0);
					pixelIsolado = true;
					break;
				}
			}

			if (pixelIsolado)
			{
				break;
			}

			loopbreak = 0;
			vector<int> copiab = {b[0], b[1]};
			b = {c[0], c[1]};
			c = {copiab[0] + deslocaY[looppoint], copiab[1] + deslocaX[looppoint]};

			vector<int> vetorBC = {c[0] - b[0], c[1] - b[1]};
			for (int j = 0; j < 8; j++)
			{
				if (vetorBC[0] == deslocaY[j] && vetorBC[1] == deslocaX[j])
				{
					looppoint = (j + 7) % 8;
					break;
				}
			}

			// Guarda o ponto na ordem (x = Col, y = Lin)
			folha.borda.push_back(Point(copiab[1], copiab[0]));
			folha.qtdePixels += 1;

			// Marca o pixel como visitado (azul) na imagem de bordas
			ImagemBase.at<Vec3b>(copiab[0], copiab[1]) = Vec3b(255, 0, 0);

		} while ((b[0] != b0[0]) || (b[1] != b0[1]));

		if (pixelIsolado || folha.qtdePixels < 300)
		{
			// Descarta ruído e continua procurando a próxima folha válida
			continue;
		}

		folha.bbox = boundingRect(folha.borda);
		return folha;
	}
}

void AnalisarImagem::CalcularMomentosHu(FolhaDetectada& folha)
{
	if (folha.borda.empty() || folha.bbox.width <= 0 || folha.bbox.height <= 0)
	{
		return;
	}

	// Isola apenas a folha atual em uma máscara binária do tamanho da bounding box
	// Isso evita interferência de outra folha caso as bounding boxes se sobreponham
	Mat mask = Mat::zeros(folha.bbox.size(), CV_8UC1);
	vector<Point> bordaLocal;
	bordaLocal.reserve(folha.borda.size());

	for (const Point& p : folha.borda)
	{
		bordaLocal.push_back(Point(p.x - folha.bbox.x, p.y - folha.bbox.y));
	}

	vector<vector<Point>> contornos = {bordaLocal};
	drawContours(mask, contornos, 0, Scalar(255), FILLED);

	// Calcula momentos espaciais/centrais da silhueta preenchida e os 7 Momentos de Hu
	Moments m = moments(mask, true);
	HuMoments(m, folha.hu.data());

	// Escala logarítmica que preserva o sinal dos valores de Hu
	for (int i = 0; i < 7; i++)
	{
		if (folha.hu[i] != 0.0)
		{
			folha.huLog[i] = -copysign(1.0, folha.hu[i]) * log10(abs(folha.hu[i]));
		}
		else
		{
			folha.huLog[i] = 0.0;
		}
	}
}

// Espécies do trabalho (teclas 1 a 6)
const vector<string> ESPECIES = {
	"Folhado",
	"Araca",
	"Quaresmeira",
	"Pessegueiro",
	"Coleus",
	"Uva_do_mato"
};

vector<FolhaDetectada> ExtrairFolhasDaImagem(AnalisarImagem& Analisador, const string& Filename, Mat& imgoriginal)
{
	imgoriginal = imread(Filename, IMREAD_COLOR);
	if (imgoriginal.empty())
	{
		cerr << "Erro ao abrir " << Filename << endl;
		return {};
	}

	Mat img = Analisador.AbrirPreProcessar(Filename);
	img = Analisador.DenoiseMorfologiaMatematica(img, 5);
	Mat imgexp = Analisador.ErosaoMorfologiaMatematicaAdjacente(img);
	Mat diff = Analisador.DiferencaImagens(img, imgexp);

	vector<FolhaDetectada> folhas;
	while (true)
	{
		FolhaDetectada folha = Analisador.SeguirFronteiras(diff);
		if (folha.qtdePixels == 0)
		{
			break;
		}
		Analisador.CalcularMomentosHu(folha);
		folhas.push_back(folha);
	}
	return folhas;
}

set<int> CarregarImagensRotuladas(const string& csvPath)
{
	set<int> rotuladas;
	ifstream arq(csvPath);
	if (!arq.is_open())
	{
		return rotuladas;
	}

	string linha;
	getline(arq, linha); // pula cabeçalho
	while (getline(arq, linha))
	{
		if (linha.empty()) { continue; }
		stringstream ss(linha);
		string campo;
		if (getline(ss, campo, ','))
		{
			try
			{
				if (campo.rfind("Imagens/", 0) == 0)
				{
					for (int i = 0; i < (int)ImagensPaths.size(); i++)
					{
						if (ImagensPaths[i] == campo)
						{
							rotuladas.insert(i);
							break;
						}
					}
				}
				else
				{
					rotuladas.insert(stoi(campo));
				}
			}
			catch (...) {}
		}
	}
	return rotuladas;
}

void ExecutarVisualizacao(AnalisarImagem& Analisador, int imgindex)
{
	if (imgindex < 0 || imgindex >= (int)ImagensPaths.size())
	{
		cerr << "Indice invalido." << endl;
		return;
	}

	string Filename = ImagensPaths[imgindex];
	Mat imgoriginal;
	vector<FolhaDetectada> folhas = ExtrairFolhasDaImagem(Analisador, Filename, imgoriginal);

	for (size_t i = 0; i < folhas.size(); i++)
	{
		const FolhaDetectada& folha = folhas[i];
		int idx = (int)i + 1;

		cout << "\nFolha " << idx
			 << " | Pixels borda: " << folha.qtdePixels
			 << " | BBox (x,y,w,h): (" << folha.bbox.x << ", " << folha.bbox.y
			 << ", " << folha.bbox.width << ", " << folha.bbox.height << ")" << endl;

		cout << "  Momentos de Hu (log): " << fixed << setprecision(8);
		for (int h = 0; h < 7; h++)
		{
			cout << folha.huLog[h] << (h < 6 ? ", " : "");
		}
		cout << endl;

		for (const Point& p : folha.borda)
		{
			imgoriginal.at<Vec3b>(p.y, p.x) = Vec3b(0, 0, 255);
		}
		rectangle(imgoriginal, folha.bbox, Scalar(0, 255, 0), 2);
		putText(imgoriginal, "Folha " + to_string(idx),
				Point(folha.bbox.x, max(20, folha.bbox.y - 8)),
				FONT_HERSHEY_SIMPLEX, 0.7, Scalar(0, 255, 0), 2);
	}

	cout << "\nTotal de folhas encontradas em " << Filename << ": " << folhas.size() << endl;

	namedWindow("Folhas - BBox e Momentos de Hu", WINDOW_NORMAL);
	imshow("Folhas - BBox e Momentos de Hu", imgoriginal);
	waitKey(0);
	destroyWindow("Folhas - BBox e Momentos de Hu");
}

void ExecutarRotulagem(AnalisarImagem& Analisador, const string& csvPath)
{
	bool arquivoExiste = ifstream(csvPath).good();
	set<int> jaRotuladas;

	if (arquivoExiste)
	{
		jaRotuladas = CarregarImagensRotuladas(csvPath);
		cout << "\nDataset existente encontrado (" << csvPath << "). "
			 << jaRotuladas.size() << " imagens ja rotuladas serao puladas.\n";
	}

	ofstream csv(csvPath, ios::app);
	if (!csv.is_open())
	{
		cerr << "Erro ao abrir " << csvPath << " para escrita." << endl;
		return;
	}

	if (!arquivoExiste)
	{
		csv << "imagem,h0,h1,h2,h3,h4,h5,h6,classe\n";
		csv.flush();
	}

	cout << "\n=== MODO DE ROTULACAO MANUAL ===" << endl;
	cout << "Pressione na janela da imagem:" << endl;
	for (size_t k = 0; k < ESPECIES.size(); k++)
	{
		cout << "  [" << (k + 1) << "] " << ESPECIES[k] << endl;
	}
	cout << "  [0] Ignorar folha/ruido" << endl;
	cout << "  [ESC ou Q] Sair e salvar progresso\n" << endl;

	namedWindow("Rotulacao Manual - PID Parte 2", WINDOW_NORMAL);

	for (int imgIdx = 0; imgIdx < (int)ImagensPaths.size(); imgIdx++)
	{
		if (jaRotuladas.count(imgIdx))
		{
			continue;
		}

		const string& Filename = ImagensPaths[imgIdx];
		cout << "Processando imagem " << imgIdx << "/" << (ImagensPaths.size() - 1)
			 << ": " << Filename << "..." << endl;

		Mat imgoriginal;
		vector<FolhaDetectada> folhas = ExtrairFolhasDaImagem(Analisador, Filename, imgoriginal);
		if (folhas.empty())
		{
			cout << "  Nenhuma folha valida encontrada." << endl;
			continue;
		}

		vector<pair<int, string>> rotulosDaImagem; // (indice_folha, classe)
		bool abortar = false;

		for (size_t f = 0; f < folhas.size(); f++)
		{
			Mat display = imgoriginal.clone();

			// Desenha as outras folhas de forma discreta
			for (size_t j = 0; j < folhas.size(); j++)
			{
				if (j != f)
				{
					rectangle(display, folhas[j].bbox, Scalar(160, 160, 160), 1);
				}
			}

			// Destaca a folha atual
			for (const Point& p : folhas[f].borda)
			{
				display.at<Vec3b>(p.y, p.x) = Vec3b(0, 0, 255);
			}
			rectangle(display, folhas[f].bbox, Scalar(0, 255, 0), 3);

			// Barra de legenda no topo
			rectangle(display, Point(0, 0), Point(display.cols, 70), Scalar(30, 30, 30), FILLED);
			string info = "Img " + to_string(imgIdx) + "/34 | Folha " + to_string(f + 1) + "/" + to_string(folhas.size());
			string legenda = "1:Folhado  2:Araca  3:Quaresmeira  4:Pessegueiro  5:Coleus  6:Uva_do_mato  0:Ignorar  ESC:Sair";
			putText(display, info, Point(15, 28), FONT_HERSHEY_SIMPLEX, 0.8, Scalar(0, 255, 255), 2);
			putText(display, legenda, Point(15, 58), FONT_HERSHEY_SIMPLEX, 0.65, Scalar(255, 255, 255), 1);

			imshow("Rotulacao Manual - PID Parte 2", display);

			while (true)
			{
				int tecla = waitKey(0) & 0xFF;

				if (tecla >= '1' && tecla <= '6')
				{
					int classeIdx = tecla - '1';
					rotulosDaImagem.push_back({(int)f, ESPECIES[classeIdx]});
					cout << "  Folha " << (f + 1) << "/" << folhas.size()
						 << " -> " << ESPECIES[classeIdx] << endl;
					break;
				}
				else if (tecla == '0')
				{
					cout << "  Folha " << (f + 1) << "/" << folhas.size() << " -> IGNORADA" << endl;
					break;
				}
				else if (tecla == 27 || tecla == 'q' || tecla == 'Q')
				{
					abortar = true;
					break;
				}
			}

			if (abortar)
			{
				break;
			}
		}

		if (abortar)
		{
			cout << "\nRotulacao interrompida. Imagem " << imgIdx
				 << " nao foi gravada para evitar dados incompletos." << endl;
			break;
		}

		// Grava todas as folhas rotuladas desta imagem no CSV
		csv << fixed << setprecision(8);
		for (const auto& item : rotulosDaImagem)
		{
			int fIdx = item.first;
			const FolhaDetectada& folha = folhas[fIdx];

			csv << Filename;

			for (int h = 0; h < 7; h++)
			{
				csv << "," << folha.huLog[h];
			}
			csv << "," << item.second << "\n";
		}
		csv.flush();
		cout << "  Imagem " << imgIdx << " salva no dataset (" << rotulosDaImagem.size() << " folhas)." << endl;
	}

	destroyWindow("Rotulacao Manual - PID Parte 2");
	cout << "\nDataset salvo em: " << csvPath << endl;
}

// -----------------------------
// PASSO 4: KNN E AVALIAÇÃO
// -----------------------------
constexpr int NUM_FEATURES = 7;

struct Amostra
{
	int imgIdx = -1;
	string imagem;
	array<double, NUM_FEATURES> features = {};
	string classe;
};

struct NormalizadorZScore
{
	array<double, NUM_FEATURES> media = {};
	array<double, NUM_FEATURES> desvio = {};

	void Ajustar(const vector<Amostra>& treino)
	{
		media.fill(0.0);
		desvio.fill(0.0);
		if (treino.empty()) { return; }

		for (const auto& a : treino)
		{
			for (int j = 0; j < NUM_FEATURES; j++)
			{
				media[j] += a.features[j];
			}
		}
		for (int j = 0; j < NUM_FEATURES; j++)
		{
			media[j] /= (double)treino.size();
		}

		for (const auto& a : treino)
		{
			for (int j = 0; j < NUM_FEATURES; j++)
			{
				double diff = a.features[j] - media[j];
				desvio[j] += diff * diff;
			}
		}
		for (int j = 0; j < NUM_FEATURES; j++)
		{
			desvio[j] = sqrt(desvio[j] / (double)treino.size());
			if (desvio[j] < 1e-12)
			{
				desvio[j] = 1.0;
			}
		}
	}

	array<double, NUM_FEATURES> Transformar(const array<double, NUM_FEATURES>& x) const
	{
		array<double, NUM_FEATURES> res = {};
		for (int j = 0; j < NUM_FEATURES; j++)
		{
			res[j] = (x[j] - media[j]) / desvio[j];
		}
		return res;
	}
};

vector<Amostra> CarregarDataset(const string& csvPath)
{
	vector<Amostra> dataset;
	ifstream arq(csvPath);
	if (!arq.is_open())
	{
		cerr << "Erro ao abrir dataset: " << csvPath << endl;
		return dataset;
	}

	string linha;
	getline(arq, linha); // pula cabeçalho

	while (getline(arq, linha))
	{
		if (!linha.empty() && linha.back() == '\r')
		{
			linha.pop_back();
		}
		if (linha.empty()) { continue; }

		stringstream ss(linha);
		string campo;
		vector<string> cols;
		while (getline(ss, campo, ','))
		{
			cols.push_back(campo);
		}

		Amostra a;
		if (cols.size() == 9)
		{
			a.imagem = cols[0];
			for (int i = 0; i < (int)ImagensPaths.size(); i++)
			{
				if (ImagensPaths[i] == a.imagem)
				{
					a.imgIdx = i;
					break;
				}
			}
			for (int j = 0; j < NUM_FEATURES; j++)
			{
				a.features[j] = stod(cols[1 + j]);
			}
			a.classe = cols[8];
		}
		else if (cols.size() >= 15)
		{
			a.imgIdx = stoi(cols[0]);
			a.imagem = cols[1];
			for (int j = 0; j < NUM_FEATURES; j++)
			{
				a.features[j] = stod(cols[7 + j]);
			}
			a.classe = cols[14];
		}
		else
		{
			continue;
		}
		dataset.push_back(a);
	}

	return dataset;
}

string ClassificarKNN(const vector<Amostra>& treinoNorm,
					  const array<double, NUM_FEATURES>& xNorm,
					  int k)
{
	if (treinoNorm.empty()) { return "Desconhecida"; }

	vector<pair<double, string>> distancias;
	distancias.reserve(treinoNorm.size());

	for (const auto& a : treinoNorm)
	{
		double soma = 0.0;
		for (int j = 0; j < NUM_FEATURES; j++)
		{
			double d = xNorm[j] - a.features[j];
			soma += d * d;
		}
		distancias.push_back({sqrt(soma), a.classe});
	}

	int kEfetivo = min(k, (int)distancias.size());
	partial_sort(distancias.begin(), distancias.begin() + kEfetivo, distancias.end(),
				 [](const auto& p1, const auto& p2) { return p1.first < p2.first; });

	// Votação majoritária; em caso de empate, vence a classe com menor soma de distâncias
	map<string, int> votos;
	map<string, double> somaDist;
	for (int i = 0; i < kEfetivo; i++)
	{
		votos[distancias[i].second]++;
		somaDist[distancias[i].second] += distancias[i].first;
	}

	string melhorClasse;
	int maxVotos = -1;
	double melhorDist = 1e18;
	for (const auto& par : votos)
	{
		const string& cls = par.first;
		int v = par.second;
		double d = somaDist[cls];
		if (v > maxVotos || (v == maxVotos && d < melhorDist))
		{
			maxVotos = v;
			melhorDist = d;
			melhorClasse = cls;
		}
	}

	return melhorClasse;
}

int IndiceEspecie(const string& nome)
{
	for (size_t i = 0; i < ESPECIES.size(); i++)
	{
		if (ESPECIES[i] == nome) { return (int)i; }
	}
	return -1;
}

void ImprimirMatrizConfusao(const vector<vector<int>>& matriz)
{
	cout << "\nMatriz de Confusao (linhas = real, colunas = previsto):\n";
	cout << left << setw(14) << "Real \\ Prev";
	for (const string& esp : ESPECIES)
	{
		cout << setw(13) << esp.substr(0, 11);
	}
	cout << "Acuracia\n";

	for (size_t i = 0; i < ESPECIES.size(); i++)
	{
		cout << left << setw(14) << ESPECIES[i].substr(0, 12);
		int totalLinha = 0;
		for (size_t j = 0; j < ESPECIES.size(); j++)
		{
			totalLinha += matriz[i][j];
			cout << setw(13) << matriz[i][j];
		}
		double acc = (totalLinha > 0) ? (100.0 * matriz[i][i] / totalLinha) : 0.0;
		cout << fixed << setprecision(1) << acc << "% (" << matriz[i][i] << "/" << totalLinha << ")\n";
	}
}

void AvaliarKNN(const string& csvPath)
{
	vector<Amostra> dataset = CarregarDataset(csvPath);
	if (dataset.empty())
	{
		cerr << "Dataset vazio ou nao encontrado. Execute --rotular primeiro." << endl;
		return;
	}

	cout << "\n=== AVALIACAO KNN (Dataset: " << dataset.size() << " folhas) ===" << endl;

	// Lista os K a testar
	vector<int> valoresK = {1, 3, 5, 7, 9};
	int melhorK = 1;
	double melhorAccLOIO = -1.0;
	vector<vector<int>> melhorMatriz;

	// 1) Leave-One-Image-Out (mais realista: todas as folhas de 1 imagem ficam fora do treino)
	set<int> imagensUnicas;
	for (const auto& a : dataset) { imagensUnicas.insert(a.imgIdx); }

	cout << "\n[1] Leave-One-Image-Out (" << imagensUnicas.size() << " imagens):\n";
	for (int k : valoresK)
	{
		int acertos = 0;
		int total = 0;
		vector<vector<int>> matriz(ESPECIES.size(), vector<int>(ESPECIES.size(), 0));

		for (int imgTeste : imagensUnicas)
		{
			vector<Amostra> treino, teste;
			for (const auto& a : dataset)
			{
				if (a.imgIdx == imgTeste) { teste.push_back(a); }
				else { treino.push_back(a); }
			}
			if (treino.empty() || teste.empty()) { continue; }

			NormalizadorZScore norm;
			norm.Ajustar(treino);

			vector<Amostra> treinoNorm = treino;
			for (auto& a : treinoNorm)
			{
				a.features = norm.Transformar(a.features);
			}

			for (const auto& t : teste)
			{
				auto featNorm = norm.Transformar(t.features);
				string pred = ClassificarKNN(treinoNorm, featNorm, k);
				int idxReal = IndiceEspecie(t.classe);
				int idxPred = IndiceEspecie(pred);
				if (idxReal >= 0 && idxPred >= 0)
				{
					matriz[idxReal][idxPred]++;
				}
				if (pred == t.classe) { acertos++; }
				total++;
			}
		}

		double acc = (total > 0) ? (100.0 * acertos / total) : 0.0;
		cout << "  K = " << k << " -> Acuracia: " << fixed << setprecision(2) << acc
			 << "% (" << acertos << "/" << total << ")" << endl;

		if (acc > melhorAccLOIO)
		{
			melhorAccLOIO = acc;
			melhorK = k;
			melhorMatriz = matriz;
		}
	}

	// 2) Leave-One-Out por folha (referência adicional)
	cout << "\n[2] Leave-One-Out por folha:\n";
	for (int k : valoresK)
	{
		int acertos = 0;
		for (size_t i = 0; i < dataset.size(); i++)
		{
			vector<Amostra> treino;
			treino.reserve(dataset.size() - 1);
			for (size_t j = 0; j < dataset.size(); j++)
			{
				if (i != j) { treino.push_back(dataset[j]); }
			}

			NormalizadorZScore norm;
			norm.Ajustar(treino);

			vector<Amostra> treinoNorm = treino;
			for (auto& a : treinoNorm)
			{
				a.features = norm.Transformar(a.features);
			}

			auto featNorm = norm.Transformar(dataset[i].features);
			string pred = ClassificarKNN(treinoNorm, featNorm, k);
			if (pred == dataset[i].classe) { acertos++; }
		}
		double acc = 100.0 * acertos / (double)dataset.size();
		cout << "  K = " << k << " -> Acuracia: " << fixed << setprecision(2) << acc
			 << "% (" << acertos << "/" << dataset.size() << ")" << endl;
	}

	cout << "\nMelhor resultado (Leave-One-Image-Out): K = " << melhorK
		 << " com " << fixed << setprecision(2) << melhorAccLOIO << "% de acerto." << endl;
	ImprimirMatrizConfusao(melhorMatriz);
}

void ExecutarClassificacaoImagem(AnalisarImagem& Analisador, const string& csvPath, int imgindex, int k)
{
	if (imgindex < 0 || imgindex >= (int)ImagensPaths.size())
	{
		cerr << "Indice invalido." << endl;
		return;
	}

	vector<Amostra> dataset = CarregarDataset(csvPath);
	if (dataset.empty())
	{
		cerr << "Dataset vazio ou nao encontrado. Execute --rotular primeiro." << endl;
		return;
	}

	// Treina excluindo folhas da propria imagem para avaliacao honesta
	vector<Amostra> treino;
	for (const auto& a : dataset)
	{
		if (a.imgIdx != imgindex) { treino.push_back(a); }
	}
	if (treino.empty()) { treino = dataset; }

	NormalizadorZScore norm;
	norm.Ajustar(treino);
	for (auto& a : treino)
	{
		a.features = norm.Transformar(a.features);
	}

	string Filename = ImagensPaths[imgindex];
	Mat imgoriginal;
	vector<FolhaDetectada> folhas = ExtrairFolhasDaImagem(Analisador, Filename, imgoriginal);

	cout << "\n=== CLASSIFICACAO DA IMAGEM " << imgindex << " (K=" << k << ") ===" << endl;
	for (size_t i = 0; i < folhas.size(); i++)
	{
		auto featNorm = norm.Transformar(folhas[i].huLog);
		string pred = ClassificarKNN(treino, featNorm, k);

		cout << "  Folha " << (i + 1) << " -> " << pred << endl;

		for (const Point& p : folhas[i].borda)
		{
			imgoriginal.at<Vec3b>(p.y, p.x) = Vec3b(0, 0, 255);
		}
		rectangle(imgoriginal, folhas[i].bbox, Scalar(0, 255, 0), 2);
		putText(imgoriginal, pred,
				Point(folhas[i].bbox.x, max(25, folhas[i].bbox.y - 8)),
				FONT_HERSHEY_SIMPLEX, 0.8, Scalar(0, 255, 0), 2);
	}

	namedWindow("Classificacao KNN", WINDOW_NORMAL);
	imshow("Classificacao KNN", imgoriginal);
	waitKey(0);
	destroyWindow("Classificacao KNN");
}

int main(int argc, char* argv[])
{
	AnalisarImagem Analisador;
	const string csvPath = "dataset.csv";

	if (argc >= 2)
	{
		string arg = argv[1];
		if (arg == "--rotular")
		{
			ExecutarRotulagem(Analisador, csvPath);
			return 0;
		}
		if (arg == "--avaliar")
		{
			AvaliarKNN(csvPath);
			return 0;
		}
		if (arg == "--classificar" && argc >= 3)
		{
			int k = (argc >= 4) ? stoi(argv[3]) : 3;
			ExecutarClassificacaoImagem(Analisador, csvPath, stoi(argv[2]), k);
			return 0;
		}
		if (arg == "--ver" && argc >= 3)
		{
			ExecutarVisualizacao(Analisador, stoi(argv[2]));
			return 0;
		}
		ExecutarVisualizacao(Analisador, stoi(arg));
		return 0;
	}

	int opcao = 0;
	cout << "=== PID Parte 2 ===" << endl;
	cout << "1 - Visualizar uma imagem (BBox + Hu)" << endl;
	cout << "2 - Rotular folhas manualmente (gerar/continuar dataset.csv)" << endl;
	cout << "3 - Avaliar KNN no dataset.csv (acuracia + matriz de confusao)" << endl;
	cout << "4 - Classificar uma imagem com KNN" << endl;
	cout << "Escolha uma opcao: ";
	cin >> opcao;

	if (opcao == 1)
	{
		int imgindex = 0;
		cout << "Escolha uma imagem entre 0-" << (ImagensPaths.size() - 1) << ": ";
		cin >> imgindex;
		ExecutarVisualizacao(Analisador, imgindex);
	}
	else if (opcao == 2)
	{
		ExecutarRotulagem(Analisador, csvPath);
	}
	else if (opcao == 3)
	{
		AvaliarKNN(csvPath);
	}
	else if (opcao == 4)
	{
		int imgindex = 0, k = 3;
		cout << "Escolha uma imagem entre 0-" << (ImagensPaths.size() - 1) << ": ";
		cin >> imgindex;
		cout << "Valor de K (ex: 3): ";
		cin >> k;
		ExecutarClassificacaoImagem(Analisador, csvPath, imgindex, k);
	}
	else
	{
		cerr << "Opcao invalida." << endl;
		return 1;
	}

	return 0;
}
