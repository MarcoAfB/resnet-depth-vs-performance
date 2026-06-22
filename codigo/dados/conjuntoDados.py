import torch
import torchvision
from torch.utils.data import DataLoader

from .transformacoes import obterTransformacoes


def obterCarregadoresDados(configuracao):
    tamanhoLote = configuracao['conjuntoDados']['tamanhoLote']
    numeroTrabalhadores = configuracao['conjuntoDados']['numeroTrabalhadores']
    diretorioDados = configuracao['conjuntoDados'].get('diretorioDados', './dados')
    semente = configuracao.get('semente', 42)

    transformacaoTreino, transformacaoTeste = obterTransformacoes(configuracao)

    conjuntoTreinoCompleto = torchvision.datasets.CIFAR10(
        root=diretorioDados, train=True, download=True, transform=transformacaoTreino
    )

    conjuntoTreinoCompletoValidacao = torchvision.datasets.CIFAR10(
        root=diretorioDados, train=True, download=True, transform=transformacaoTeste
    )

    tamanhoTreino = 40000
    gerador = torch.Generator().manual_seed(semente)

    indices = torch.randperm(len(conjuntoTreinoCompleto), generator=gerador).tolist()
    indicesTreino = indices[:tamanhoTreino]
    indicesValidacao = indices[tamanhoTreino:]

    conjuntoTreino = torch.utils.data.Subset(conjuntoTreinoCompleto, indicesTreino)
    conjuntoValidacao = torch.utils.data.Subset(
        conjuntoTreinoCompletoValidacao,
        indicesValidacao
    )

    conjuntoTeste = torchvision.datasets.CIFAR10(
        root=diretorioDados, train=False, download=True, transform=transformacaoTeste
    )

    carregadorTreino = DataLoader(
        conjuntoTreino, batch_size=tamanhoLote, shuffle=True,
        num_workers=numeroTrabalhadores, pin_memory=True
    )

    carregadorValidacao = DataLoader(
        conjuntoValidacao, batch_size=tamanhoLote, shuffle=False,
        num_workers=numeroTrabalhadores, pin_memory=True
    )

    carregadorTeste = DataLoader(
        conjuntoTeste, batch_size=tamanhoLote, shuffle=False,
        num_workers=numeroTrabalhadores, pin_memory=True
    )

    return carregadorTreino, carregadorValidacao, carregadorTeste
