"""Unit operations library and registry for ChemSim."""

from chemsim.units.base import UnitOperation
from chemsim.units.boundary import Feed, Product
from chemsim.units.column import (
    Absorber,
    Column,
    EquilibriumStageModel,
    RateBasedStageModel,
    StageModel,
    Stripper,
)
from chemsim.units.compressor import Compressor
from chemsim.units.control import CalculatorBlock, SetBlock
from chemsim.units.dcc import DirectContactCooler
from chemsim.units.flash import Flash
from chemsim.units.heat_exchanger import HeatExchanger
from chemsim.units.heater import Heater
from chemsim.units.internals import (
    PACKING_REGISTRY,
    TRAY_REGISTRY,
    PackingSpec,
    TraySpec,
    clear_packings,
    clear_trays,
    get_packing,
    get_tray,
    list_packings,
    list_trays,
    register_packing,
    register_tray,
)
from chemsim.units.makeup import SolventMakeup
from chemsim.units.membrane import Membrane
from chemsim.units.mixer import Mixer
from chemsim.units.multistage_compressor import MultiStageCompressor
from chemsim.units.process_units_advanced import (
    Adsorber,
    Expander,
    PipeSegment,
    ShortcutColumn,
    ThreePhaseFlash,
)
from chemsim.units.pump import Pump
from chemsim.units.reactor import Reactor
from chemsim.units.reactors_advanced import (
    EquilibriumReactor,
    GibbsReactor,
    KineticReactor,
)
from chemsim.units.reclaimer import Reclaimer
from chemsim.units.splitter import Splitter
from chemsim.units.valve import Valve
from chemsim.units.water_wash import WaterWash

UNIT_CLASSES: dict[str, type[UnitOperation]] = {
    "Feed": Feed,
    "Product": Product,
    "Mixer": Mixer,
    "Splitter": Splitter,
    "Heater": Heater,
    "Pump": Pump,
    "Compressor": Compressor,
    "MultiStageCompressor": MultiStageCompressor,
    "Valve": Valve,
    "Flash": Flash,
    "HeatExchanger": HeatExchanger,
    "SolventMakeup": SolventMakeup,
    "DirectContactCooler": DirectContactCooler,
    "WaterWash": WaterWash,
    "Reclaimer": Reclaimer,
    "Reactor": Reactor,
    "EquilibriumReactor": EquilibriumReactor,
    "GibbsReactor": GibbsReactor,
    "KineticReactor": KineticReactor,
    "Expander": Expander,
    "PipeSegment": PipeSegment,
    "ThreePhaseFlash": ThreePhaseFlash,
    "Adsorber": Adsorber,
    "ShortcutColumn": ShortcutColumn,
    "Membrane": Membrane,
    "Column": Column,
    "Absorber": Absorber,
    "Stripper": Stripper,
    "Set": SetBlock,
    "Calculator": CalculatorBlock,
}

__all__ = [
    "Absorber",
    "Adsorber",
    "CalculatorBlock",
    "Column",
    "Compressor",
    "DirectContactCooler",
    "EquilibriumReactor",
    "EquilibriumStageModel",
    "Expander",
    "Feed",
    "Flash",
    "GibbsReactor",
    "HeatExchanger",
    "Heater",
    "KineticReactor",
    "Membrane",
    "Mixer",
    "MultiStageCompressor",
    "PACKING_REGISTRY",
    "PackingSpec",
    "PipeSegment",
    "Product",
    "Pump",
    "RateBasedStageModel",
    "Reactor",
    "Reclaimer",
    "SetBlock",
    "ShortcutColumn",
    "SolventMakeup",
    "Splitter",
    "StageModel",
    "Stripper",
    "TRAY_REGISTRY",
    "ThreePhaseFlash",
    "TraySpec",
    "UNIT_CLASSES",
    "UnitOperation",
    "Valve",
    "WaterWash",
    "clear_packings",
    "clear_trays",
    "get_packing",
    "get_tray",
    "list_packings",
    "list_trays",
    "register_packing",
    "register_tray",
]
