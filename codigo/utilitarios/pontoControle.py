import logging
import os

import torch

registrador = logging.getLogger(__name__)


def _traduzirChaveEstadoModelo(chave):
    if chave.startswith('conv1.'):
        return chave.replace('conv1.', 'convolucaoInicial.', 1)
    if chave.startswith('bn1.'):
        return chave.replace('bn1.', 'normalizacaoInicial.', 1)
    if chave.startswith('fc.'):
        return chave.replace('fc.', 'classificador.', 1)

    chaveTraduzida = chave
    if chaveTraduzida.startswith('layers.'):
        chaveTraduzida = chaveTraduzida.replace('layers.', 'camadas.', 1)

    return (
        chaveTraduzida
        .replace('.conv1.', '.convolucao1.')
        .replace('.bn1.', '.normalizacao1.')
        .replace('.conv2.', '.convolucao2.')
        .replace('.bn2.', '.normalizacao2.')
        .replace('.shortcut.', '.atalho.')
    )


def _traduzirEstadoModeloLegado(estadoModelo):
    return {
        _traduzirChaveEstadoModelo(chave): valor
        for chave, valor in estadoModelo.items()
    }


def salvarPontoControle(
    estado,
    melhorModelo,
    diretorioPontoControle,
    nomeArquivo='pontoControle.pth'
):
    os.makedirs(diretorioPontoControle, exist_ok=True)
    caminhoArquivo = os.path.join(diretorioPontoControle, nomeArquivo)
    torch.save(estado, caminhoArquivo)

    if melhorModelo:
        caminhoMelhorModelo = os.path.join(diretorioPontoControle, 'melhorModelo.pth')
        torch.save(estado, caminhoMelhorModelo)


def carregarPontoControle(
    caminhoArquivo,
    modelo,
    otimizador=None
):
    if not os.path.isfile(caminhoArquivo):
        raise FileNotFoundError(f"Nenhum ponto de controle encontrado em '{caminhoArquivo}'")

    estado = torch.load(caminhoArquivo, map_location=torch.device('cpu'))
    estadoModelo = estado.get('estadoModelo', estado.get('state_dict'))
    if estadoModelo is None:
        raise KeyError("O ponto de controle nao contem estado do modelo.")

    modelo.load_state_dict(_traduzirEstadoModeloLegado(estadoModelo))

    estadoOtimizador = estado.get('otimizador', estado.get('optimizer'))
    if otimizador and estadoOtimizador:
        otimizador.load_state_dict(estadoOtimizador)

    return estado
