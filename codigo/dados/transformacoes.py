import torchvision.transforms as transforms


def obterTransformacoes(configuracao):
    mediaCifar10 = (0.4914, 0.4822, 0.4465)
    desvioCifar10 = (0.2023, 0.1994, 0.2010)

    transformacoesTreino = [
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mediaCifar10, desvioCifar10),
    ]

    transformacoesTeste = [
        transforms.ToTensor(),
        transforms.Normalize(mediaCifar10, desvioCifar10),
    ]

    return transforms.Compose(transformacoesTreino), transforms.Compose(transformacoesTeste)
