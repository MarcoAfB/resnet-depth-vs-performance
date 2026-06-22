import torch


def calcularAcuracia(saidas, alvos):
    _, preditos = torch.max(saidas.data, 1)
    total = alvos.size(0)
    corretos = (preditos == alvos).sum().item()
    return 100 * corretos / total
