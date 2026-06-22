import os

import matplotlib.pyplot as plt


def plotarCurvasTreinamento(historico, diretorioSalvar):
    os.makedirs(diretorioSalvar, exist_ok=True)
    epocas = range(1, len(historico['perdaTreino']) + 1)

    plt.figure(figsize=(8, 6))
    plt.plot(epocas, historico['perdaTreino'], label='Perda Treino')
    plt.plot(epocas, historico['perdaValidacao'], label='Perda Validacao')
    plt.title('Perda de Treino e Validacao')
    plt.xlabel('Epocas')
    plt.ylabel('Perda')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(diretorioSalvar, 'curvaPerda.png'), dpi=300, bbox_inches='tight')
    plt.close()

    plt.figure(figsize=(8, 6))
    plt.plot(epocas, historico['acuraciaTreino'], label='Acuracia Treino')
    plt.plot(epocas, historico['acuraciaValidacao'], label='Acuracia Validacao')
    plt.title('Acuracia de Treino e Validacao')
    plt.xlabel('Epocas')
    plt.ylabel('Acuracia (%)')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(diretorioSalvar, 'curvaAcuracia.png'), dpi=300, bbox_inches='tight')
    plt.close()


def plotarComparacoes(
    historicos,
    resultados,
    contagemParametros,
    temposTreino,
    diretorioSalvar
):
    os.makedirs(diretorioSalvar, exist_ok=True)

    modelos = list(historicos.keys())
    if not modelos:
        return

    plt.figure(figsize=(10, 6))
    for nomeModelo, historico in historicos.items():
        epocas = range(1, len(historico['perdaValidacao']) + 1)
        plt.plot(epocas, historico['perdaValidacao'], label=f'{nomeModelo} Perda Validacao')
    plt.title('Comparacao de Perda na Validacao')
    plt.xlabel('Epocas')
    plt.ylabel('Perda')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(diretorioSalvar, 'comparacaoPerda.png'), dpi=300, bbox_inches='tight')
    plt.close()

    plt.figure(figsize=(10, 6))
    for nomeModelo, historico in historicos.items():
        epocas = range(1, len(historico['acuraciaValidacao']) + 1)
        plt.plot(epocas, historico['acuraciaValidacao'], label=f'{nomeModelo} Acuracia Validacao')
    plt.title('Comparacao de Acuracia na Validacao')
    plt.xlabel('Epocas')
    plt.ylabel('Acuracia (%)')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(diretorioSalvar, 'comparacaoAcuracia.png'), dpi=300, bbox_inches='tight')
    plt.close()

    metricasParaPlotar = [
        ('acuracia', 'Acuracia'),
        ('precisao', 'Precisao'),
        ('revocacao', 'Revocacao'),
        ('f1Score', 'F1Score'),
    ]
    for metrica, rotulo in metricasParaPlotar:
        plt.figure(figsize=(8, 6))
        valores = [resultados[modelo][metrica] for modelo in modelos]
        plt.bar(modelos, valores, color=['skyblue', 'lightgreen', 'salmon'][:len(modelos)])
        plt.title(f'Comparacao de {rotulo}')
        plt.ylabel(rotulo)
        plt.grid(axis='y')
        plt.savefig(
            os.path.join(diretorioSalvar, f'comparacao{rotulo}Barras.png'),
            dpi=300,
            bbox_inches='tight'
        )
        plt.close()

    plt.figure(figsize=(8, 6))
    valores = [contagemParametros[modelo] for modelo in modelos]
    plt.bar(modelos, valores, color=['skyblue', 'lightgreen', 'salmon'][:len(modelos)])
    plt.title('Comparacao do Numero de Parametros')
    plt.ylabel('Parametros')
    plt.grid(axis='y')
    plt.savefig(
        os.path.join(diretorioSalvar, 'comparacaoParametrosBarras.png'),
        dpi=300,
        bbox_inches='tight'
    )
    plt.close()

    plt.figure(figsize=(8, 6))
    valores = [temposTreino[modelo] for modelo in modelos]
    plt.bar(modelos, valores, color=['skyblue', 'lightgreen', 'salmon'][:len(modelos)])
    plt.title('Comparacao do Tempo de Treino')
    plt.ylabel('Tempo (segundos)')
    plt.grid(axis='y')
    plt.savefig(
        os.path.join(diretorioSalvar, 'comparacaoTempoTreinoBarras.png'),
        dpi=300,
        bbox_inches='tight'
    )
    plt.close()
