#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <array>
#include <set>
#include <opencv2/opencv.hpp>

using namespace std;
using namespace cv;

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

// ==================== FUNÇÕES NOVAS PARA CIRCULARIDADE ====================
void CalcularCircularidade(FolhaDetectada& folha) {
	if (folha.borda.size() < 3) {
		folha.circularidade = 0.0;
		return;
	}
	double perimetro = arcLength(folha.borda, true);
	double area = contourArea(folha.borda);
	if (perimetro == 0) {
		folha.circularidade = 0.0;
	} else {
		folha.circularidade = (4.0 * CV_PI * area) / (perimetro * perimetro);
	}
}

vector<FolhaDetectada> ExtrairFolhasDaImagem(AnalisarImagem& Analisador, const string& Filename, Mat& imgoriginal) {
	imgoriginal = imread(Filename, IMREAD_COLOR);
	if (imgoriginal.empty()) {
		cerr << "Erro ao abrir " << Filename << endl;
		return {};
	}
	Mat img = Analisador.AbrirPreProcessar(Filename);
	img = Analisador.DenoiseMorfologiaMatematica(img, 5);
	Mat imgexp = Analisador.ErosaoMorfologiaMatematicaAdjacente(img);
	Mat diff = Analisador.DiferencaImagens(img, imgexp);
	vector<FolhaDetectada> folhas;
	while (true) {
		FolhaDetectada folha = Analisador.SeguirFronteiras(diff);
		if (folha.qtdePixels == 0) break;
		Analisador.CalcularMomentosHu(folha);
		CalcularCircularidade(folha);
		folhas.push_back(folha);
	}
	return folhas;
}

// ==================== MAIN PARA CRIAÇÃO DO DATASET ====================
const vector<string> ESPECIES = {
	"Folhado", "Araca", "Quaresmeira", "Pessegueiro", "Coleus", "Uva_do_mato"
};

int main() {
	AnalisarImagem Analisador;
	string csvPath = "dataset.csv";
	bool arquivoExiste = ifstream(csvPath).good();
	
	ofstream csv(csvPath, ios::app);
	if (!csv.is_open()) {
		cerr << "Erro ao criar " << csvPath << endl;
		return 1;
	}
	
	if (!arquivoExiste) {
		csv << "h0,h1,h2,h3,h4,h5,h6,circularidade,classe\n";
		csv.flush();
	}
	
	cout << "=== CRIAÇÃO DE DATASET ===" << endl;
	cout << "Teclas: [1-6] Espécie | [0] Ignorar | [ESC] Sair" << endl;
	for (size_t k = 0; k < ESPECIES.size(); k++)
		cout << "  [" << (k + 1) << "] " << ESPECIES[k] << endl;
	
	namedWindow("Rotulação", WINDOW_NORMAL);
	
	for (int imgIdx = 0; imgIdx < (int)ImagensPaths.size(); imgIdx++) {
		string Filename = ImagensPaths[imgIdx];
		cout << "\nImagem " << imgIdx << ": " << Filename << endl;
		
		Mat imgoriginal;
		vector<FolhaDetectada> folhas = ExtrairFolhasDaImagem(Analisador, Filename, imgoriginal);
		
		if (folhas.empty()) {
			cout << "  Nenhuma folha encontrada." << endl;
			continue;
		}
		
		for (size_t f = 0; f < folhas.size(); f++) {
			Mat display = imgoriginal.clone();
			
			for (const Point& p : folhas[f].borda)
				display.at<Vec3b>(p.y, p.x) = Vec3b(0, 0, 255);
			rectangle(display, folhas[f].bbox, Scalar(0, 255, 0), 3);
			
			string info = "Folha " + to_string(f + 1) + "/" + to_string(folhas.size());
			putText(display, info, Point(15, 28), FONT_HERSHEY_SIMPLEX, 0.8, Scalar(0, 255, 255), 2);
			
			imshow("Rotulação", display);
			
			int tecla = waitKey(0) & 0xFF;
			if (tecla == 27 || tecla == 'q' || tecla == 'Q') {
				cout << "Saindo..." << endl;
				destroyWindow("Rotulação");
				return 0;
			}
			
			if (tecla >= '1' && tecla <= '6') {
				int classeIdx = tecla - '1';
				string classe = ESPECIES[classeIdx];
				
				csv << fixed;
				for (int h = 0; h < 7; h++)
					csv << folhas[f].huLog[h] << ",";
				csv << folhas[f].circularidade << "," << classe << "\n";
				csv.flush();
				
				cout << "  -> " << classe << endl;
			} else if (tecla == '0') {
				cout << "  -> IGNORADA" << endl;
			}
		}
	}
	
	destroyWindow("Rotulação");
	cout << "\nDataset salvo em: " << csvPath << endl;
	return 0;
}
