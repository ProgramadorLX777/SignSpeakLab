from bus_eventos import BusEventos
from traductor import Traductor
import reconocedor_lab

bus = BusEventos()
traductor = Traductor(bus)

reconocedor_lab.iniciar(bus, traductor)