from pathlib import Path

import numpy as np
import pytest

from thinreg.model import write_png
from tools.batch_flat import audit_export, find_existing, inventory, process_group


def test_flat_inventory_keeps_polarizations_and_sample_numbers_separate(tmp_path):
    for name in ('sample_r1_xpl001.png', 'sample_r1_xpl002.png',
                 'sample_r1_ppl001.png', 'sample_r2_xpl001.png',
                 'missing_reference_xpl002.png', 'other.txt'):
        (tmp_path / name).touch()
    groups, ignored = inventory(tmp_path)
    assert {name: len(paths) for name, paths in groups.items()} == {
        'sample_r1_xpl': 2, 'sample_r1_ppl': 1, 'sample_r2_xpl': 1}
    assert len(ignored) == 2


def test_export_resume_flags_changed_sources_and_rejects_corrupt_output(tmp_path):
    source = tmp_path / 'raw'
    source.mkdir()
    name = 'sample_r1_ppl'
    image = np.arange(24 * 24 * 3, dtype=np.uint8).reshape(24, 24, 3)
    original = source / (name + '001.png')
    write_png(original, image)
    run = tmp_path / 'run'
    for subdirectory in ('projects', 'groups', 'logs'):
        (run / subdirectory).mkdir(parents=True)
    output = tmp_path / 'ppl'
    paths = [str(original)]
    record = process_group(name, paths, str(run), str(output))
    assert record['status'] == 'complete', record.get('error')
    assert record['audit']['matrix_replay_exact']
    destination = Path(record['export']['path'])
    previous, rejected = find_existing(output, name, paths)
    assert previous['status'] == 'existing'
    assert previous['audit']['source_hashes_verified']
    assert not rejected

    # The explicit skip-completed policy retains an old export, while recording
    # that it came from different bytes. New-output audits remain strict.
    write_png(original, 255 - image)
    previous, rejected = find_existing(output, name, paths)
    assert previous is not None and not rejected
    assert not previous['audit']['source_hashes_verified']
    assert len(previous['audit']['changed_sources']) == 1
    with pytest.raises(ValueError, match='本次配准版本内容不同'):
        audit_export(destination, paths, replay=True)

    (destination / 'images' / (name + '001.png')).write_bytes(b'broken')
    previous, rejected = find_existing(output, name, paths)
    assert previous is None
    assert '输出校验不通过' in rejected[0]['reason']
