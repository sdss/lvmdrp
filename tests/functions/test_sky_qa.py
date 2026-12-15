# encoding: utf-8

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

from lvmdrp.functions import sky_qa  # noqa: E402


def test_run_qa_creates_the_qa_folder(tmp_path, monkeypatch):
    """run_qa writes its PDF into a qa folder that does not exist yet."""
    monkeypatch.setattr(sky_qa, 'read_rssfile', lambda rssfile: (None,) * 7)
    monkeypatch.setattr(sky_qa, 'create_sky_table', lambda *args: (None,) * 13)
    for name in ('plot_intro', 'plot_stats', 'plotmap_line', 'plotmap_cont'):
        monkeypatch.setattr(sky_qa, name, lambda *args: plt.figure())

    outfile = tmp_path / 'qa' / 'skyQA_1234'
    sky_qa.run_qa('lvmSFrame-00001234.fits', str(outfile))

    assert (tmp_path / 'qa' / 'skyQA_1234.pdf').is_file()
