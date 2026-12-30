# encoding: utf-8
#
# @Author: Alfredo Mejía-Narváez
# @Date: Jun 7, 2022
# @Filename: bismask.py
# @License: BSD 3-Clause
# @Copyright: SDSS-V LVM

from copy import copy
from enum import IntFlag, auto


class classproperty(object):
    """taken from https://bit.ly/3yrErQr"""

    def __init__(self, f):
        self.f = f

    def __get__(self, obj, owner):
        return self.f(owner)


class BaseBitmask(IntFlag):
    def _as_bitmask(self):
        fmt_string = "{:0" + str(len(self.__class__.__members__)) + "b}"
        return fmt_string.format(self.value)

    def get_name(self):
        """names of the flags set, separated by commas ('' if none)"""
        # NOTE: Python >= 3.11 gives combined flags a name of its own, 'A|B'
        return ",".join(name for name, flag in self.__class__.__members__.items() if self.value & flag.value)

    def __str__(self):
        return f"{self.value}"

    def __eq__(self, flag):
        if isinstance(flag, self.__class__):
            pass
        elif isinstance(flag, str):
            flag = self.__class__[flag.upper()]
        elif isinstance(flag, int):
            flag = self.__class__(flag)
        else:
            try:
                return super().__eq__(flag)
            except:
                raise

        return self.value == flag.value

    def __ne__(self, flag):
        if isinstance(flag, self.__class__):
            pass
        elif isinstance(flag, str):
            flag = self.__class__[flag.upper()]
        elif isinstance(flag, int):
            flag = self.__class__(flag)
        else:
            try:
                return super().__ne__(flag)
            except:
                raise

        return self.value != flag.value

    def __add__(self, flag):
        if isinstance(flag, self.__class__):
            pass
        elif isinstance(flag, str):
            flag = self.__class__[flag.upper()]
        elif isinstance(flag, int):
            flag = self.__class__(flag)
        else:
            try:
                return super().__add__(flag)
            except:
                raise

        return self | flag

    def __contains__(self, flag):
        if isinstance(flag, self.__class__):
            pass
        elif isinstance(flag, str):
            flag = self.__class__[flag.upper()]
        elif isinstance(flag, int):
            flag = self.__class__(flag)
        else:
            try:
                return super().__contains__(flag)
            except:
                raise

        return (self & flag) == flag


class RawFrameQuality(BaseBitmask):
    GOOD = auto()  # bit whether a raw frame is good for reduction
    BAD = auto()  # bit whether a raw frame is bad for reduction
    TEST = auto()  # bit whether a raw frame is for instrument testing purposes


class ReductionStatus(BaseBitmask):
    # mutually exclusive bits
    IN_PROGRESS = auto()  # bit whether a reduction is in progress
    FINISHED = auto()  # bit whether a reduction has succesfully finished
    FAILED = auto()  # bit whether a reduction has failed

    @classproperty
    def MUTUALLY_EXCLUSIVE_BITS(cls):
        return ("IN_PROGRESS", "FINISHED", "FAILED")

    def __add__(self, flag):
        if isinstance(flag, self.__class__):
            pass
        elif isinstance(flag, str):
            flag = self.__class__[flag.upper()]
        elif isinstance(flag, int):
            flag = self.__class__(flag)
        else:
            try:
                return super().__add__(flag)
            except:
                raise

        new = copy(self)
        flag_exclusive = set(flag.get_name().split(",")).intersection(
            self.MUTUALLY_EXCLUSIVE_BITS
        )
        if flag_exclusive:
            to_remove = set(self.MUTUALLY_EXCLUSIVE_BITS).difference(flag_exclusive)
            for bit in to_remove:
                bit = self.__class__[bit]
                if bit in self:
                    new = self ^ bit
        return new | flag


class ReductionStage(BaseBitmask):
    # completed reduction steps
    UNREDUCED = auto()  # exposure not reduced
    PREPROCESSED = auto()  # trimmed overscan region
    CALIBRATED = auto()  # bias, dark and pixelflat calibrated
    COSMIC_CLEAN = auto()  # cosmic ray cleaned
    STRAY_CLEAN = auto()  # stray light subtracted
    FIBERS_FOUND = auto()  # fiberflat fibers located along the column
    FIBERS_TRACED = auto()  # fiberflat fibers traces along the dispersion axis
    SPECTRA_EXTRACTED = (
        auto()
    )  # extracted the fiber spectra of any arc, flat, or science frames
    WAVELENGTH_SOLVED = auto()  # arc fiber wavelength solution found
    WAVELENGTH_RESAMPLED = (
        auto()
    )  # fiber wavelength resampled to common wavelength/LSF vector


# NOTE: the values below are in the headers, the drpall and the documentation: never change or reuse one
class ExposureQuality(BaseBitmask):
    """flags of an exposure (DRPQUAL), set in lvmdrp.qa.quality"""
    CHANNELB = 1 << 0  # A flag is set in channel b (DRPQUALB).
    CHANNELR = 1 << 1  # A flag is set in channel r (DRPQUALR).
    CHANNELZ = 1 << 2  # A flag is set in channel z (DRPQUALZ).
    RAWBAD = 1 << 3  # Marked as not good in the raw data (QAQUAL).
    HDRDEFAULT = 1 << 4  # A value was missing in the raw header, a default was used.
    SCIPOSITION = 1 << 5  # Position of the science telescope not from its guider.
    SKYEPOSITION = 1 << 6  # Position of the SkyE telescope not from its guider.
    SKYWPOSITION = 1 << 7  # Position of the SkyW telescope not from its guider.
    NOPOSITION = 1 << 8  # Position of a telescope missing.
    FLUXCALMIXED = 1 << 9  # The channels are calibrated with different methods.
    SKYINPUT = 1 << 10  # The sky model used a substitute for outside data.
    SKYFALLBACK = 1 << 11  # Another sky method was used than the one requested.
    SENSBR = 1 << 12  # The flux calibrations of b and r do not agree with each other.
    SENSRZ = 1 << 13  # The flux calibrations of r and z do not agree with each other.
    LIGHTLOST = 1 << 14  # The light stopped before the end of the exposure (LITFLAG 'lost').
    LIGHTSUSPECT = 1 << 15  # The light may have stopped before the end (LITFLAG 'suspected').
    NOEXPTIME = 1 << 16  # The exposure time is 0 or missing.


class ChannelQuality(BaseBitmask):
    """flags of one channel (DRPQUALB, DRPQUALR, DRPQUALZ), set in lvmdrp.qa.quality"""
    FLUXCALNONE = 1 << 0  # Not flux calibrated.
    FLUXCALFALLBACK = 1 << 1  # Another flux calibration method was used than the one requested.
    FLUXCALNOREF = 1 << 2  # No reference curve to check the flux calibration against.
    PWVDEFAULT = 1 << 3  # The flux calibration used the default water vapor.
    FLATNONE = 1 << 4  # Not corrected for the large-scale flat-field error.
    FLATMODEL = 1 << 5  # That correction is from the model only (information).
    SHIFTNONE = 1 << 6  # The fiber shifts of a camera could not be measured.
    SHIFTSUBST = 1 << 7  # Several fiber blocks of a camera have a substitute shift.
    WAVENONE = 1 << 8  # A spectrograph has no wavelength correction from the sky lines.
    SATURATED = 1 << 9  # Many pixels of a camera are saturated.
    SKYFAIL = 1 << 10  # No sky subtracted from the science fibers.
    SCIUNRELIABLE = 1 << 11  # The SCI flux calibration was used, and is unreliable (SCIFLG).
    CALIBPROBLEM = 1 << 12  # The calibrations used have an ERROR in the list of problems of their epoch.
    CALIBMISSING = 1 << 13  # A camera without bias, pixel flat, pixel mask or gain, which is masked.
    MODUNCERTAIN = 1 << 14  # The MOD flux calibration was used, and its expected error (MODERR) is large.
    SENSLOW = 1 << 15  # Low sensitivity: much less light than normal (SENSFAC).
    SENSPOOR = 1 << 16  # Very low sensitivity: too little light for science (SENSFAC); SENSLOW is set too.
    SENSHIGH = 1 << 17  # More light than possible (SENSFAC): the flux calibration is wrong.

    @classproperty
    def COUNTS(cls):
        """the flags that say something against the counts themselves"""
        return cls.SHIFTNONE | cls.SHIFTSUBST | cls.SATURATED | cls.CALIBMISSING


class FiberQuality(BaseBitmask):
    """flags of a fiber (column drpqual of the SLITMAP), set in lvmdrp.qa.quality"""
    SHIFTSUBSTB = 1 << 0  # Block extracted with a substitute shift, in b.
    SHIFTSUBSTR = 1 << 1  # The same in r.
    SHIFTSUBSTZ = 1 << 2  # The same in z.
    WAVENONEB = 1 << 3  # No wavelength correction from the sky lines, in b.
    WAVENONER = 1 << 4  # The same in r.
    WAVENONEZ = 1 << 5  # The same in z.
    NOSKYB = 1 << 6  # Good fiber without sky subtraction, in b.
    NOSKYR = 1 << 7  # The same in r.
    NOSKYZ = 1 << 8  # The same in z.
    CALIBMISSINGB = 1 << 9  # Masked, no bias, pixel flat, pixel mask or gain, in b.
    CALIBMISSINGR = 1 << 10  # The same in r.
    CALIBMISSINGZ = 1 << 11  # The same in z.


# the flags of the exposure, in the card DRPQUAL
QualityFlag = ExposureQuality


class PixMask(BaseBitmask):
    # fiber bitmasks
    NOPLUG = auto()
    BADTRACE = auto()
    BADFLAT = auto()
    BADARC = auto()
    MANYBADCOLUMNS = auto()
    MANYREJECTED = auto()
    LARGESHIFT = auto()
    BADSKYFIBER = auto()
    NEARWHOPPER = auto()
    WHOPPER = auto()
    SMEARIMAGE = auto()
    SMEARHIGHSN = auto()
    SMEARMEDSN = auto()
    DEADFIBER = auto()
    # pixel bitmasks
    SATURATION = auto()
    BADPIX = auto()
    COSMIC = auto()
    NEARBADPIXEL = auto()
    LOWFLAT = auto()
    FULLREJECT = auto()
    PARTIALREJECT = auto()
    SCATTEREDLIGHT = auto()
    CROSSTALK = auto()
    NOSKY = auto()
    BRIGHTSKY = auto()
    NODATA = auto()
    COMBINEREJ = auto()
    BADFLUXFACTOR = auto()
    BADSKYCHI = auto()


# define flag name constants
STATUS = list(ReductionStatus.__members__.keys())
STAGE = list(ReductionStage.__members__.keys())
FLAGS = list(QualityFlag.__members__.keys())

if __name__ == "__main__":
    status = ReductionStatus(0)
    stage = ReductionStage.UNREDUCED
    print(status.get_name(), stage.get_name())
    status += "IN_PROGRESS"
    print(status.get_name(), stage.get_name())
    stage += ReductionStage.PREPROCESSED
    print(status.get_name(), stage.get_name())
    stage += ReductionStage.CALIBRATED
    print(status.get_name(), stage.get_name())
    status += ReductionStatus.FINISHED
    print(status.get_name(), stage.get_name())
    status += ReductionStatus.IN_PROGRESS
    print(status.get_name(), stage.get_name())
    stage += ReductionStage.FIBERS_FOUND
    print(status.get_name(), stage.get_name())
    status += ReductionStatus.FINISHED
    print(status.get_name(), stage.get_name())
    print("finished" in status)
    status = ReductionStatus.IN_PROGRESS
    print(status.get_name(), stage.get_name())
    stage += ReductionStage.PREPROCESSED | ReductionStage.CALIBRATED
    print(status.get_name(), stage.get_name())
