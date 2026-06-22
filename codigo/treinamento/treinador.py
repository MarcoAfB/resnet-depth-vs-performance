import os
import time

import torch
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter

from ..utilitarios.paradaAntecipada import ParadaAntecipada
from ..utilitarios.pontoControle import salvarPontoControle
from .metricas import calcularAcuracia


class Treinador:
    def __init__(
        self,
        modelo,
        carregadorTreino,
        carregadorValidacao,
        criterio,
        otimizador,
        agendador,
        dispositivo,
        configuracao,
        registrador
    ):
        self.modelo = modelo
        self.carregadorTreino = carregadorTreino
        self.carregadorValidacao = carregadorValidacao
        self.criterio = criterio
        self.otimizador = otimizador
        self.agendador = agendador
        self.dispositivo = dispositivo
        self.epocas = configuracao['treinamento']['epocas']
        self.nomeExperimento = configuracao['experimento']['nome']
        self.registrador = registrador

        self.diretorioPontosControle = os.path.join(
            'saidas', 'pontosDeControle', self.nomeExperimento
        )
        self.diretorioRegistros = os.path.join(
            'saidas', 'registros', self.nomeExperimento
        )
        self.escritor = SummaryWriter(log_dir=self.diretorioRegistros)

        self.melhorAcuraciaValidacao = 0.0
        self.paradaAntecipada = None

        if 'paradaAntecipada' in configuracao['treinamento']:
            paciencia = configuracao['treinamento']['paradaAntecipada'].get('paciencia', 10)
            deltaMinimo = configuracao['treinamento']['paradaAntecipada'].get('deltaMinimo', 0.0)
            self.paradaAntecipada = ParadaAntecipada(
                paciencia=paciencia,
                deltaMinimo=deltaMinimo
            )

    def treinarEpoca(self, epoca):
        self.modelo.train()
        perdaAcumulada = 0.0
        acuraciaAcumulada = 0.0

        tempoInicio = time.time()

        for entradas, alvos in self.carregadorTreino:
            entradas = entradas.to(self.dispositivo)
            alvos = alvos.to(self.dispositivo)

            self.otimizador.zero_grad()
            saidas = self.modelo(entradas)
            perda = self.criterio(saidas, alvos)
            perda.backward()
            self.otimizador.step()

            perdaAcumulada += perda.item() * entradas.size(0)
            acuraciaAcumulada += calcularAcuracia(saidas, alvos) * entradas.size(0)

        perdaEpoca = perdaAcumulada / len(self.carregadorTreino.dataset)
        acuraciaEpoca = acuraciaAcumulada / len(self.carregadorTreino.dataset)

        tempoDecorrido = time.time() - tempoInicio
        self.registrador.info(
            f"Epoca {epoca}/{self.epocas} - "
            f"Perda Treino: {perdaEpoca:.4f}, "
            f"Acuracia Treino: {acuraciaEpoca:.2f}%, "
            f"Tempo: {tempoDecorrido:.2f}s"
        )

        return perdaEpoca, acuraciaEpoca

    def validarEpoca(self):
        self.modelo.eval()
        perdaAcumulada = 0.0
        acuraciaAcumulada = 0.0

        with torch.no_grad():
            for entradas, alvos in self.carregadorValidacao:
                entradas = entradas.to(self.dispositivo)
                alvos = alvos.to(self.dispositivo)
                saidas = self.modelo(entradas)
                perda = self.criterio(saidas, alvos)

                perdaAcumulada += perda.item() * entradas.size(0)
                acuraciaAcumulada += calcularAcuracia(saidas, alvos) * entradas.size(0)

        perdaEpoca = perdaAcumulada / len(self.carregadorValidacao.dataset)
        acuraciaEpoca = acuraciaAcumulada / len(self.carregadorValidacao.dataset)

        self.registrador.info(
            f"Validacao - Perda Validacao: {perdaEpoca:.4f}, "
            f"Acuracia Validacao: {acuraciaEpoca:.2f}%"
        )

        return perdaEpoca, acuraciaEpoca

    def ajustar(self):
        historico = {
            'perdaTreino': [],
            'acuraciaTreino': [],
            'perdaValidacao': [],
            'acuraciaValidacao': []
        }

        self.registrador.info(
            f"Iniciando treinamento por {self.epocas} epocas em {self.dispositivo}"
        )

        for epoca in range(1, self.epocas + 1):
            perdaTreino, acuraciaTreino = self.treinarEpoca(epoca)
            perdaValidacao, acuraciaValidacao = self.validarEpoca()

            if self.agendador:
                if isinstance(self.agendador, optim.lr_scheduler.ReduceLROnPlateau):
                    self.agendador.step(perdaValidacao)
                else:
                    self.agendador.step()

            taxaAprendizadoAtual = self.otimizador.param_groups[0]['lr']
            self.registrador.info(f"Taxa de aprendizado: {taxaAprendizadoAtual:.6f}")

            self.escritor.add_scalar('Perda/Treino', perdaTreino, epoca)
            self.escritor.add_scalar('Perda/Validacao', perdaValidacao, epoca)
            self.escritor.add_scalar('Acuracia/Treino', acuraciaTreino, epoca)
            self.escritor.add_scalar('Acuracia/Validacao', acuraciaValidacao, epoca)
            self.escritor.add_scalar('TaxaAprendizado', taxaAprendizadoAtual, epoca)

            historico['perdaTreino'].append(perdaTreino)
            historico['acuraciaTreino'].append(acuraciaTreino)
            historico['perdaValidacao'].append(perdaValidacao)
            historico['acuraciaValidacao'].append(acuraciaValidacao)

            melhorModelo = acuraciaValidacao > self.melhorAcuraciaValidacao
            if melhorModelo:
                self.melhorAcuraciaValidacao = acuraciaValidacao

            estado = {
                'epoca': epoca,
                'estadoModelo': self.modelo.state_dict(),
                'otimizador': self.otimizador.state_dict(),
                'melhorAcuraciaValidacao': self.melhorAcuraciaValidacao,
            }
            salvarPontoControle(estado, melhorModelo, self.diretorioPontosControle)

            if self.paradaAntecipada:
                self.paradaAntecipada(perdaValidacao)
                if self.paradaAntecipada.interromper:
                    self.registrador.info(f"Parada antecipada acionada na epoca {epoca}")
                    break

        self.escritor.close()
        self.registrador.info(
            "Treinamento concluido. "
            f"Melhor acuracia de validacao: {self.melhorAcuraciaValidacao:.2f}%"
        )
        return historico
