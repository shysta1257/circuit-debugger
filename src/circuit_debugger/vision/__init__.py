"""Photo -> circuit. Needs the ``vision`` extra: ``pip install -e ".[vision]"``.

Pipeline: find the board and warp it to a top-down view (board.py), map pixels to
holes (grid.py), turn detection boxes into pin positions (pins.py), and build a
Circuit that the rule checker and compare() understand (pipeline.py).
"""
