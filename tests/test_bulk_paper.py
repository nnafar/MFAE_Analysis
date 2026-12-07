"""Paper standard of saved bulk figures: no title, text readable on A4."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from mfae.bulk.plots import paper  # noqa: E402  (installs the savefig hook)


def test_single_plot_loses_its_titles_and_small_text_grows(tmp_path):
    fig, ax = plt.subplots(figsize=(10, 4))      # wider than A4 text: shrinks 1.6x
    ax.plot([1, 2], [1, 2])
    ax.set_title("A title", fontweight='bold')
    fig.suptitle("Figure title")
    ax.set_xlabel("x", fontsize=5)
    ax.tick_params(labelsize=4)
    fig.savefig(tmp_path / "a.pdf")
    assert ax.get_title() == "" and not fig._suptitle.get_visible()
    scale = paper.print_scale(fig)
    assert ax.xaxis.label.get_fontsize() >= paper.MIN_LABEL_PT * scale - 1e-9
    assert all(t.get_fontsize() >= paper.MIN_TEXT_PT * scale - 1e-9
               for t in ax.get_xticklabels() if t.get_text())
    plt.close(fig)


def test_panel_labels_stay_in_multi_panel_figures(tmp_path):
    fig, axes = plt.subplots(1, 2, figsize=(6, 3))
    axes[0].set_title("Body", fontweight='bold')
    axes[1].set_title("Protrusion")
    fig.suptitle("Overall")
    fig.savefig(tmp_path / "b.pdf")
    assert [a.get_title() for a in axes] == ["Body", "Protrusion"]
    assert axes[0].title.get_fontweight() == 'normal'
    assert not fig._suptitle.get_visible()
    plt.close(fig)


def test_larger_sizes_are_kept_and_long_labels_wrap(tmp_path):
    fig, ax = plt.subplots(figsize=(4, 1.5))
    ax.set_xlabel("big", fontsize=20)
    ax.set_ylabel("Rate: m (um/s) if Linear; b (-) if Power-Law, a long label")
    fig.savefig(tmp_path / "c.pdf")
    assert ax.xaxis.label.get_fontsize() == 20
    assert "\n" in ax.get_ylabel()
    # flat plots are made taller
    assert ax.get_position().height * fig.get_size_inches()[1] >= paper.MIN_AXES_HEIGHT_IN * 0.9
    plt.close(fig)


def test_can_be_switched_off(tmp_path, monkeypatch):
    monkeypatch.setattr(paper, "ENABLED", False)
    fig, ax = plt.subplots()
    ax.set_title("kept")
    fig.savefig(tmp_path / "d.pdf")
    assert ax.get_title() == "kept"
    plt.close(fig)


def test_savefig_survives_module_reload(tmp_path):
    """Spyder reloads mfae before each run; saving must not recurse."""
    import importlib
    import matplotlib.pyplot as plt
    from mfae.bulk.plots import paper
    for _ in range(3):
        importlib.reload(paper)
        paper.install()
    fig, ax = plt.subplots()
    ax.plot([0, 1])
    fig.savefig(tmp_path / "x.png")
    plt.close(fig)
    assert (tmp_path / "x.png").exists()


def test_y_axis_starts_at_zero():
    import matplotlib.pyplot as plt
    from mfae.bulk.plots import paper
    fig, axes = plt.subplots(1, 4)
    axes[0].plot([1, 2, 3], [200, 300, 400])           # positive, far from 0
    axes[1].plot([1, 2, 3], [-5, 3, 4])                # goes below zero
    axes[2].plot([1, 2, 3], [200, 300, 400]); axes[2].set_yscale('log')
    axes[3].barh(['a', 'b'], [1, 2])                   # categories on y
    cat_before = axes[3].get_ylim()
    paper.start_y_at_zero(fig)
    lo, hi = axes[0].get_ylim()
    assert lo < 0 and abs(lo) <= 0.05 * hi
    assert axes[1].get_ylim()[0] < -5
    assert axes[2].get_ylim()[0] > 0
    assert axes[3].get_ylim() == cat_before
    plt.close(fig)
