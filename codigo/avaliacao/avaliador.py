import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)

classesCifar10 = [
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck'
]


class Avaliador:
    def __init__(
        self,
        modelo,
        carregadorTeste,
        dispositivo,
        registrador
    ):
        self.modelo = modelo
        self.carregadorTeste = carregadorTeste
        self.dispositivo = dispositivo
        self.registrador = registrador

    def avaliar(self):
        self.modelo.eval()
        todasPredicoes = []
        todosAlvos = []

        with torch.no_grad():
            for entradas, alvos in self.carregadorTeste:
                entradas = entradas.to(self.dispositivo)
                alvos = alvos.to(self.dispositivo)
                saidas = self.modelo(entradas)
                _, predicoes = torch.max(saidas, 1)

                todasPredicoes.extend(predicoes.cpu().numpy())
                todosAlvos.extend(alvos.cpu().numpy())

        acuracia = accuracy_score(todosAlvos, todasPredicoes)
        precisao = precision_score(todosAlvos, todasPredicoes, average='macro', zero_division=0)
        revocacao = recall_score(todosAlvos, todasPredicoes, average='macro', zero_division=0)
        f1Score = f1_score(todosAlvos, todasPredicoes, average='macro', zero_division=0)

        metricas = {
            'acuracia': acuracia,
            'precisao': precisao,
            'revocacao': revocacao,
            'f1Score': f1Score
        }

        relatorio = classification_report(
            todosAlvos,
            todasPredicoes,
            target_names=classesCifar10,
            zero_division=0
        )

        self.registrador.info("Resultados da avaliacao:")
        self.registrador.info(
            f"Acuracia: {acuracia:.4f}, Precisao: {precisao:.4f}, "
            f"Revocacao: {revocacao:.4f}, F1: {f1Score:.4f}"
        )
        self.registrador.info(f"Relatorio de classificacao:{relatorio}")

        return metricas, torch.tensor(todosAlvos), torch.tensor(todasPredicoes)
