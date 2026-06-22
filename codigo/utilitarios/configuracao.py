import yaml


def carregarConfiguracao(caminhoConfiguracao):
    with open(caminhoConfiguracao, 'r', encoding='utf-8') as arquivo:
        return yaml.safe_load(arquivo)
