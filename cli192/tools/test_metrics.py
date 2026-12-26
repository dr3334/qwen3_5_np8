"""使用最小日志夹具，保证缺失整列、少一步或重复上报均拒绝。"""
import unittest

from lfm_metrics import COMMON, aggregate, detail


def row(name='single-01-gprof'):
    return dict(run=name, warm=False, decode_steps=128, prefill_ms=28, decode_ms_est=800, decode_tps=160)


LINES = ['LFM_DECODE steps=128 total_ms=800.000 first_ms=6.25',
         'LFM_FIRST id_us=28000 print_us=35000',
         'LFM_CALLS prefill=1 decode=128 bind128=12 bind1=1536']
LINES += [f'LFM_PERF {k} 128 128000' for k in sorted(COMMON | {'conv_append'})]
OK = '\n'.join(LINES)


class Metrics(unittest.TestCase):
    def test_rounds(self):
        rows = [detail(OK, 'gprof', row()) for _ in range(5)]
        result = aggregate(rows, 5)
        self.assertEqual((result['steps'], result['conv_append_us']), (640, 1))
        for item in rows:
            del item['conv_append_us']
        with self.assertRaises(ValueError):
            aggregate([row(), dict(row(), pick_us=1)], 2)

    def test_required(self):
        for line in LINES:
            for bad in (OK.replace(line, ''), OK + '\n' + line):
                with self.subTest(line=line), self.assertRaises(ValueError):
                    detail(bad, 'gprof', row())

    def test_invalid(self):
        for bad in ('conv_append 127 128000', 'conv_append 128 0', 'conv_append 128 nan', 'unknown 128 128000'):
            with self.assertRaises(ValueError):
                detail(OK.replace('conv_append 128 128000', bad), 'gprof', row())
        for before, after in [('bind1=1536', 'bind1=12'), ('steps=128','steps=127'), ('800.000','812.000')]:
            with self.assertRaises(ValueError):
                detail(OK.replace(before, after), 'gprof', row())


if __name__ == '__main__':
    unittest.main()
