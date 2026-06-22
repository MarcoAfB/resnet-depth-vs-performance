import logging
import os
import sys


def configurarRegistrador(nome, diretorioRegistros):
    os.makedirs(diretorioRegistros, exist_ok=True)

    registrador = logging.getLogger(nome)
    registrador.setLevel(logging.INFO)

    if registrador.hasHandlers():
        registrador.handlers.clear()

    formatador = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

    manipuladorConsole = logging.StreamHandler(sys.stdout)
    manipuladorConsole.setFormatter(formatador)
    registrador.addHandler(manipuladorConsole)

    arquivoRegistro = os.path.join(diretorioRegistros, 'treinamento.log')
    manipuladorArquivo = logging.FileHandler(arquivoRegistro, encoding='utf-8')
    manipuladorArquivo.setFormatter(formatador)
    registrador.addHandler(manipuladorArquivo)

    return registrador
