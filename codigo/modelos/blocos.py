import torch
import torch.nn as nn


class BlocoResidual(nn.Module):
    expansao = 1

    def __init__(self, canaisEntrada, canaisSaida, passo=1):
        super().__init__()

        self.convolucao1 = nn.Conv2d(
            canaisEntrada, canaisSaida, kernel_size=3,
            stride=passo, padding=1, bias=False
        )
        self.normalizacao1 = nn.BatchNorm2d(canaisSaida)
        self.ativacao = nn.ReLU(inplace=True)

        self.convolucao2 = nn.Conv2d(
            canaisSaida, canaisSaida, kernel_size=3,
            stride=1, padding=1, bias=False
        )
        self.normalizacao2 = nn.BatchNorm2d(canaisSaida)

        self.atalho = nn.Sequential()
        if passo != 1 or canaisEntrada != canaisSaida:
            self.atalho = nn.Sequential(
                nn.Conv2d(
                    canaisEntrada, canaisSaida, kernel_size=1,
                    stride=passo, bias=False
                ),
                nn.BatchNorm2d(canaisSaida)
            )

    def forward(self, entrada):
        identidade = self.atalho(entrada)

        saida = self.convolucao1(entrada)
        saida = self.normalizacao1(saida)
        saida = self.ativacao(saida)

        saida = self.convolucao2(saida)
        saida = self.normalizacao2(saida)

        saida += identidade
        saida = self.ativacao(saida)

        return saida
