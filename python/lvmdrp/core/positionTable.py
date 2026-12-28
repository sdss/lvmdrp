import numpy


class PositionTable(object):
    def __init__(
        self,
        shape=None,
        size=None,
        arc_position_x=None,
        arc_position_y=None,
        good_fibers=None,
        fiber_type=None,
    ):
        if shape is None:
            self._shape = None
        else:
            self._shape = shape

        if size is None:
            self._size = None
        else:
            self._size = size

        if arc_position_x is None:
            self._arc_position_x = None
        else:
            self._arc_position_x = numpy.array(arc_position_x)

        if arc_position_y is None:
            self._arc_position_y = None
        else:
            self._arc_position_y = numpy.array(arc_position_y)

        if good_fibers is None:
            self._good_fibers = None
        else:
            self._good_fibers = numpy.array(good_fibers)

        try:
            self._fiber_type = numpy.array(fiber_type)
        except Exception:
            self._fiber_type = None

    def loadTxtPosTab(self, file):
        dat = open(file, "r")
        lines = dat.readlines()
        dat.close()
        line = lines[0].split()
        self._shape = line[0]
        self._size = (float(line[1]), float(line[2]))
        fibers = len(lines) - 1
        pos_x = numpy.zeros(fibers, dtype=numpy.float32)
        pos_y = numpy.zeros(fibers, dtype=numpy.float32)
        good = numpy.zeros(fibers, dtype=numpy.uint8)
        if len(lines[1].split()) > 4:
            fiber_type = numpy.empty(fibers, dtype="|S3")
        for i in range(1, fibers + 1):
            line = lines[i].split()
            pos_x[i - 1] = float(line[1])
            pos_y[i - 1] = float(line[2])
            good[i - 1] = int(line[3])
            if len(line) > 4:
                fiber_type[i - 1] = line[4]
        self._arc_position_x = pos_x
        self._arc_position_y = pos_y
        self._good_fibers = good
        if len(line) > 4:
            self._fiber_type = fiber_type


    def append(self, pos_tab):
        self._pos_x = numpy.concatenate((self._pos_x, pos_tab._pos_x))
        self._pos_y = numpy.concatenate((self._pos_y, pos_tab._pos_y))
        self._good = numpy.concatenate((self._good, pos_tab._good))
        if self._types is not None and pos_tab._types is not None:
            self._types = numpy.concatenate((self._types, pos_tab._types))

    def offsetPosTab(self, offset_x, offset_y):
        self._arc_position_x = self._arc_position_x + offset_x
        self._arc_position_y = self._arc_position_y + offset_y


    def distance(self, x_ref, y_ref):
        distance = numpy.sqrt(
            (x_ref - self._arc_position_x) ** 2 + (y_ref - self._arc_position_y) ** 2
        )
        return distance


