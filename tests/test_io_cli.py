from pathlib import Path
import unittest,tempfile,json
import numpy as np
from pg_range.io import load_profile,load_initialization,write_json,read_rows,write_rows
from pg_range.cli import main
from pg_range.pipeline import score_saved

class TestIOAndCLI(unittest.TestCase):
    def test_json_has_no_nonstandard_nan_and_preserves_array_types(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'output.json';write_json(path,{'x':np.array([1.,np.nan,np.inf]),'n':np.int64(3)})
            self.assertEqual(json.loads(path.read_text()),{'x':[1.,None,None],'n':3})
    def test_multicase_profile_requires_unique_case_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'input.npz';np.savez(path,x_mm=[.25,.75],counts=[[1,2],[3,4]],case_id=['a','b'],n_primary=[10,20])
            with self.assertRaises(ValueError):load_profile(path)
            x,counts,meta=load_profile(path,'b');np.testing.assert_array_equal(counts,[3,4]);self.assertEqual(meta['n_primary'],20)
            with self.assertRaises(ValueError):load_profile(path,'missing')
    def test_csv_profile_and_initialization_use_explicit_schemas(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'profile.csv';write_rows(p,[{'x_mm':.25,'counts':2},{'x_mm':.75,'counts':3}])
            x,c,_=load_profile(p);np.testing.assert_array_equal(c,[2,3])
            a=Path(tmp)/'init.npz';np.savez(a,params=np.zeros(10),starts_params=np.zeros((4,10)),starts_objective=np.arange(4))
            self.assertEqual(set(load_initialization(a)),{'params','starts_params','starts_objective'})
    def test_calibration_bank_rejects_lower_count_or_missing_exposure(self):
        row=dict(case_id='A_100',material='A',energy_mev='100',n_primary='10000000',method='TC',position_mm='5',dose_r80_mm='6')
        with self.assertRaises(ValueError):score_saved([row])
        row.pop('n_primary')
        with self.assertRaises(ValueError):score_saved([row])
    def test_cli_version_does_not_start_computations(self):
        with self.assertRaises(SystemExit) as exc:main(['--version'])
        self.assertEqual(exc.exception.code,0)
    def test_cli_missing_input_fails_without_creating_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            target=Path(tmp)/'out.json'
            with self.assertRaises(SystemExit) as exc:main(['fit','--input',str(Path(tmp)/'missing.csv'),'--output',str(target)])
            self.assertEqual(exc.exception.code,2);self.assertFalse(target.exists())

if __name__=='__main__':unittest.main()
