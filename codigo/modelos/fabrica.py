from .resnet import ResNet


def criarResNet(profundidade, numeroClasses=10):
    totalBlocos = (profundidade - 2) // 2

    if totalBlocos == 1:
        numeroBlocos = [1, 0, 0]
    elif totalBlocos == 2:
        numeroBlocos = [1, 1, 0]
    else:
        resto = totalBlocos % 3
        blocosPrimeiraCamada = totalBlocos // 3 + (1 if resto > 0 else 0)
        blocosSegundaCamada = totalBlocos // 3 + (1 if resto > 1 else 0)
        blocosTerceiraCamada = totalBlocos // 3
        numeroBlocos = [
            blocosPrimeiraCamada,
            blocosSegundaCamada,
            blocosTerceiraCamada
        ]

    canais = [16, 32, 64]

    return ResNet(
        numeroBlocos=numeroBlocos,
        canais=canais,
        numeroClasses=numeroClasses
    )
