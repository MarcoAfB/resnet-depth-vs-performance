import json
import os
import time

import torch
import torch.optim as optim

from codigo.avaliacao.avaliador import Avaliador
from codigo.avaliacao.graficos import plotarComparacoes, plotarCurvasTreinamento
from codigo.avaliacao.matrizConfusao import plotarMatrizConfusao
from codigo.dados.conjuntoDados import obterCarregadoresDados
from codigo.modelos.fabrica import criarResNet
from codigo.treinamento.perdas import obterFuncaoPerda
from codigo.treinamento.treinador import Treinador
from codigo.utilitarios.configuracao import carregarConfiguracao
from codigo.utilitarios.registrador import configurarRegistrador
from codigo.utilitarios.semente import definirSemente


def contarParametros(modelo):
    return sum(parametro.numel() for parametro in modelo.parameters() if parametro.requires_grad)


def executarExperimento(caminhoConfiguracao):
    configuracao = carregarConfiguracao(caminhoConfiguracao)
    definirSemente(configuracao.get('semente', 42))

    nomeExperimento = configuracao['experimento']['nome']
    diretorioRegistros = os.path.join('saidas', 'registros', nomeExperimento)
    registrador = configurarRegistrador(nomeExperimento, diretorioRegistros)

    registrador.info(f"Iniciando experimento: {nomeExperimento}")

    dispositivo = torch.device(
        configuracao['dispositivo'] if torch.cuda.is_available() else 'cpu'
    )
    registrador.info(f"Usando dispositivo: {dispositivo}")

    carregadorTreino, carregadorValidacao, carregadorTeste = obterCarregadoresDados(configuracao)

    modelo = criarResNet(
        profundidade=configuracao['modelo']['profundidade'],
        numeroClasses=configuracao['modelo']['numeroClasses']
    )
    modelo = modelo.to(dispositivo)

    numeroParametros = contarParametros(modelo)
    registrador.info(f"Parametros do modelo: {numeroParametros:,}")

    criterio = obterFuncaoPerda()

    tipoOtimizador = configuracao['otimizador']['tipo'].lower()
    taxaAprendizado = float(configuracao['otimizador']['taxaAprendizado'])
    decaimentoPeso = float(configuracao['otimizador']['decaimentoPeso'])

    if tipoOtimizador == 'adam':
        otimizador = optim.Adam(
            modelo.parameters(),
            lr=taxaAprendizado,
            weight_decay=decaimentoPeso
        )
    elif tipoOtimizador == 'sgd':
        otimizador = optim.SGD(
            modelo.parameters(),
            lr=taxaAprendizado,
            momentum=0.9,
            weight_decay=decaimentoPeso
        )
    elif tipoOtimizador == 'adamw':
        otimizador = optim.AdamW(
            modelo.parameters(),
            lr=taxaAprendizado,
            weight_decay=decaimentoPeso
        )
    else:
        raise ValueError(f"Otimizador nao suportado: {tipoOtimizador}")

    tipoAgendador = configuracao['agendador']['tipo'].lower()
    if tipoAgendador in ('cosseno', 'cosine'):
        agendador = optim.lr_scheduler.CosineAnnealingLR(
            otimizador,
            T_max=configuracao['treinamento']['epocas']
        )
    elif tipoAgendador in ('passo', 'step'):
        agendador = optim.lr_scheduler.StepLR(otimizador, step_size=30, gamma=0.1)
    else:
        agendador = None

    treinador = Treinador(
        modelo,
        carregadorTreino,
        carregadorValidacao,
        criterio,
        otimizador,
        agendador,
        dispositivo,
        configuracao,
        registrador
    )

    tempoInicio = time.time()
    historico = treinador.ajustar()
    tempoTreino = time.time() - tempoInicio

    registrador.info(f"Treinamento concluido em {tempoTreino:.2f} segundos.")

    avaliador = Avaliador(modelo, carregadorTeste, dispositivo, registrador)
    metricas, alvos, predicoes = avaliador.avaliar()

    diretorioFiguras = os.path.join('saidas', 'figuras', nomeExperimento)
    plotarCurvasTreinamento(historico, diretorioFiguras)
    plotarMatrizConfusao(alvos, predicoes, os.path.join(diretorioFiguras, 'matrizConfusao.png'))

    resultados = {
        'historico': historico,
        'metricas': metricas,
        'numeroParametros': numeroParametros,
        'tempoTreino': tempoTreino,
        'configuracao': configuracao
    }

    with open(os.path.join(diretorioRegistros, 'resultados.json'), 'w', encoding='utf-8') as arquivo:
        json.dump(resultados, arquivo, indent=2)

    registrador.info(f"Experimento {nomeExperimento} finalizado com sucesso.")


def gerarRelatorio():
    print("Gerando relatorio final e comparacoes...")
    baseRegistros = os.path.join('saidas', 'registros')
    experimentos = ['resnet5', 'resnet15', 'resnet30']

    historicos = {}
    metricas = {}
    contagemParametros = {}
    temposTreino = {}
    configuracoes = {}

    for experimento in experimentos:
        arquivoResultados = os.path.join(baseRegistros, experimento, 'resultados.json')
        if not os.path.exists(arquivoResultados):
            print(
                f"Resultados de {experimento} nao encontrados em {arquivoResultados}. "
                "Execute os experimentos primeiro!"
            )
            return

        with open(arquivoResultados, 'r', encoding='utf-8') as arquivo:
            dados = json.load(arquivo)

        historicos[experimento] = dados['historico']
        metricas[experimento] = dados['metricas']
        contagemParametros[experimento] = dados['numeroParametros']
        temposTreino[experimento] = dados['tempoTreino']
        configuracoes[experimento] = dados['configuracao']

    diretorioComparacao = os.path.join('saidas', 'figuras', 'comparacao')
    plotarComparacoes(
        historicos,
        metricas,
        contagemParametros,
        temposTreino,
        diretorioComparacao
    )

    os.makedirs(os.path.join('saidas', 'relatorios'), exist_ok=True)
    caminhoRelatorio = os.path.join('saidas', 'relatorios', 'relatorioFinal.md')

    with open(caminhoRelatorio, 'w', encoding='utf-8') as arquivo:
        arquivo.write("# Relatorio Final: Impacto da Profundidade em ResNets (CIFAR-10)\n\n")

        arquivo.write("## 1. Objetivo do experimento\n")
        arquivo.write(
            "Analisar como a profundidade de uma rede residual "
            "(ResNet-5, ResNet-15, ResNet-30) influencia o desempenho, "
            "o custo computacional e a capacidade de generalizacao na "
            "classificacao de imagens do conjunto de dados CIFAR-10. Foi implementada "
            "uma arquitetura ResNet customizada baseada na literatura padrao, "
            "onde blocos residuais sao compostos por pares de convolucoes 3x3.\n\n"
        )

        arquivo.write("## 2. Configuracoes utilizadas\n")
        for experimento in experimentos:
            configuracao = configuracoes[experimento]
            arquivo.write(
                f"- **{experimento}**: Profundidade alvo "
                f"{configuracao['modelo']['profundidade']}, "
                f"Tamanho do lote: {configuracao['conjuntoDados']['tamanhoLote']}, "
                f"Epocas: {configuracao['treinamento']['epocas']}\n"
            )
        arquivo.write("\n")

        arquivo.write("## Resultados quantitativos\n\n")
        arquivo.write(
            "| Modelo | Parametros | Acuracia | Precisao | Revocacao | "
            "F1-Score | Tempo de treino (s) |\n"
        )
        arquivo.write("|---|---|---|---|---|---|---|\n")
        for experimento in experimentos:
            arquivo.write(
                f"| {experimento} | {contagemParametros[experimento]:,} | "
                f"{metricas[experimento]['acuracia']:.4f} | "
                f"{metricas[experimento]['precisao']:.4f} | "
                f"{metricas[experimento]['revocacao']:.4f} | "
                f"{metricas[experimento]['f1Score']:.4f} | "
                f"{temposTreino[experimento]:.2f} |\n"
            )
        arquivo.write("\n")

        arquivo.write("## Discussao e conclusoes\n\n")
        arquivo.write("### Impacto do aumento da profundidade e desempenho final\n")
        arquivo.write(
            "Observando a tabela acima e os graficos gerados na pasta "
            "`saidas/figuras/comparacao/`, podemos analisar como o numero "
            "de blocos residuais afeta o modelo. O aumento da profundidade "
            "expande a capacidade de representacao, geralmente traduzindo-se "
            "em maior precisao, F1-score e acuracia. Redes mais rasas, como "
            "a ResNet-5, tendem a extrair representacoes menos abstratas, "
            "limitando o desempenho final quando comparadas a arquiteturas "
            "mais robustas.\n\n"
        )

        arquivo.write("### Generalizacao e convergencia\n")
        arquivo.write(
            "Modelos mais profundos tendem a aprender atributos mais complexos. "
            "As curvas de validacao exibem o comportamento da generalizacao "
            "para diferentes capacidades do modelo. Pela natureza do conjunto "
            "de dados CIFAR-10 e do data augmentation utilizado, a convergencia "
            "tende a ser estavel, e as conexoes de atalho atuam mitigando "
            "problemas de degradacao e de gradiente desvanecente.\n\n"
        )

        arquivo.write("### Custo computacional\n")
        arquivo.write(
            "Conforme mensurado pelo tempo de treinamento listado, o custo "
            "de hardware e processamento cresce com a profundidade devido ao "
            "maior volume de FLOPs por passagem direta e retropropagacao. Para aplicacoes "
            "praticas, a escolha da ResNet ideal deve equilibrar a melhoria "
            "na acuracia com o aumento no custo computacional.\n"
        )

    print(f"Relatorio gerado com sucesso em {caminhoRelatorio}")


if __name__ == '__main__':
    modo = 'treino'
    caminhoConfiguracao = 'configuracoes/resnet5.yaml'

    if modo == 'treino':
        print(f"Executando treinamento com o arquivo: {caminhoConfiguracao}")
        executarExperimento(caminhoConfiguracao)
    elif modo == 'relatorio':
        gerarRelatorio()
