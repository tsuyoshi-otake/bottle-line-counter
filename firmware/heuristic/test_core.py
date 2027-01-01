# SPDX-License-Identifier: MIT
"""Behavioural tests, independent of the recorded frames and GT."""
import subprocess, struct, tempfile, unittest
from pathlib import Path

HERE=Path(__file__).resolve().parent
CANVAS=512*192


class Counter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory()
        cls.dir=Path(cls.tmp.name)
        subprocess.run(['cc','-O2','-Wall','-Wextra','-Werror','-std=c11','-fsanitize=undefined',
                        '-fno-sanitize-recover=all','core.c','host.c','-o',str(cls.dir/'host')],cwd=HERE,check=True)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def sequence(self,frames):
        path=self.dir/'frames.bin'
        with path.open('wb') as f:
            f.write(struct.pack('<4I',0x354c5442,len(frames),5,25))
            for centers in frames:
                im=bytearray([95])*(3*CANVAS)
                for x in centers:
                    for y in range(30,46):
                        i=y*512+x-8
                        im[i:i+17]=bytes([229])*17
                f.write(im)
        log=subprocess.check_output([str(self.dir/'host'),str(path)],text=True)
        return [l for l in log.splitlines() if l.startswith('CROSS ')]

    def test_blank(self):
        self.assertEqual(self.sequence([()]*16),[])

    def test_single(self):
        self.assertEqual(len(self.sequence([(204,),(193,),(182,),(173,)])),1)

    def test_pause_then_restart(self):
        self.assertEqual(len(self.sequence([(194,)]+[(182,)]*15+[(172,)])),1)

    def test_backward(self):
        self.assertEqual(self.sequence([(162,),(171,),(182,),(193,)]),[])

    def test_unarmed_and_vibration(self):
        self.assertEqual(self.sequence([(180,),(181,),(180,),(175,)]),[])
        self.assertEqual(self.sequence([(191,),(181,),(180,),(182,)]),[])

    def test_lost_then_recovered(self):
        self.assertEqual(len(self.sequence([(195,),(186,),(),(173,)])),1)

    def test_no_duplicate_after_return(self):
        self.assertEqual(len(self.sequence([(194,),(180,),(174,),(183,),(191,),(181,),(174,)])),1)

    def test_two(self):
        self.assertEqual(len(self.sequence([(192,235),(179,222),(166,209),(153,196),(140,183),(127,170)])),2)

    def test_expired(self):
        self.assertEqual(self.sequence([(191,)]+[()]*6+[(170,)]),[])


if __name__=='__main__':
    unittest.main()
