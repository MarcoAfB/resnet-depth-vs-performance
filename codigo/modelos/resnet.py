import torch
import torch.nn as nn

from .blocos import BlocoResidual


class ResNet(nn.Module):
    def __init__(self, numeroBlocos, canais, numeroClasses=10):
        super().__init__()
        self.canaisEntrada = canais[0]

        self.convolucaoInicial = nn.Conv2d(
            3, self.canaisEntrada, kernel_size=3,
            stride=1, padding=1, bias=False
        )
        self.normalizacaoInicial = nn.BatchNorm2d(self.canaisEntrada)
        self.ativacao = nn.ReLU(inplace=True)

        self.camadas = nn.ModuleList()
        for indice in range(len(numeroBlocos)):
            passo = 1 if indice == 0 else 2
            canaisSaida = canais[indice]
            self.camadas.append(
                self._criarCamada(BlocoResidual, canaisSaida, numeroBlocos[indice], passo)
            )

        self.poolingMedio = nn.AdaptiveAvgPool2d((1, 1))
        self.classificador = nn.Linear(self.canaisEntrada, numeroClasses)

    def _criarCamada(
        self,
        bloco,
        canaisSaida,
        numeroBlocos,
        passo
    ):
        if numeroBlocos == 0:
            return nn.Sequential()

        passos = [passo] + [1] * (numeroBlocos - 1)
        camadas = []
        for passoAtual in passos:
            camadas.append(bloco(self.canaisEntrada, canaisSaida, passoAtual))
            self.canaisEntrada = canaisSaida * bloco.expansao

        return nn.Sequential(*camadas)

    def forward(self, entrada):
        saida = self.ativacao(
            self.normalizacaoInicial(self.convolucaoInicial(entrada))
        )

        for camada in self.camadas:
            saida = camada(saida)

        saida = self.poolingMedio(saida)
        saida = torch.flatten(saida, 1)
        saida = self.classificador(saida)
        return saida
