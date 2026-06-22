import os

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

classesCifar10 = [
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck'
]


def plotarMatrizConfusao(alvos, predicoes, caminhoSalvar):
    matriz = confusion_matrix(alvos.numpy(), predicoes.numpy())

    plt.figure(figsize=(10, 8))
    sns.heatmap(
        matriz,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=classesCifar10,
        yticklabels=classesCifar10
    )
    plt.title('Matriz de Confusao')
    plt.ylabel('Rotulo Real')
    plt.xlabel('Rotulo Predito')

    os.makedirs(os.path.dirname(caminhoSalvar), exist_ok=True)
    plt.savefig(caminhoSalvar, dpi=300, bbox_inches='tight')
    plt.close()
