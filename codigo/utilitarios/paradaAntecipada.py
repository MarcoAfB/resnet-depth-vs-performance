class ParadaAntecipada:
    def __init__(self, paciencia=10, deltaMinimo=0.0):
        self.paciencia = paciencia
        self.deltaMinimo = deltaMinimo
        self.contador = 0
        self.melhorPerda = None
        self.interromper = False

    def __call__(self, perdaValidacao):
        if self.melhorPerda is None:
            self.melhorPerda = perdaValidacao
        elif perdaValidacao > self.melhorPerda - self.deltaMinimo:
            self.contador += 1
            if self.contador >= self.paciencia:
                self.interromper = True
        else:
            self.melhorPerda = perdaValidacao
            self.contador = 0
