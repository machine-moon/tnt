"""The TENT method: adapt normalization affine parameters by test entropy minimization."""

from tnt.tent._entropy import softmax_entropy as softmax_entropy
from tnt.tent._norm import NORM_TYPES as NORM_TYPES
from tnt.tent._norm import NoNormalizationError as NoNormalizationError
from tnt.tent._norm import ParameterShare as ParameterShare
from tnt.tent._norm import adapted_parameters as adapted_parameters
from tnt.tent._norm import configure as configure
from tnt.tent._norm import parameter_share as parameter_share
from tnt.tent._tent import Tent as Tent
