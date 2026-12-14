import utilBasicRun

import unittest
import numpy as np
import os, sys
import yaml
from RawContainer.utilVrf import vrf
from AA_DnsVrfTimBrooks import DnsVrfTimBrooks

class TestDnsVrfTimBrooks(unittest.TestCase):
    
    def test_Dns(self):
        sYamlPath = r"./AA_BasicRun/A_DataSet/AA_DnsVrfTimBrooksUT.yaml"
        myDns = DnsVrfTimBrooks(sYamlPath)
        myDns.Process()

        with open(sYamlPath, 'r') as f:
            config_yaml = yaml.safe_load(f)
            sVrfPathStd = config_yaml['VrfStdPath']
        vrfOutCur = vrf(myDns.sVrfOutPath)
        vrfStd = vrf(sVrfPathStd)
        assert vrfOutCur == vrfStd, f"Output vrf doesn't match std: {vrfOutCur} != {vrfStd}"

        self.assertEqual(vrfOutCur, vrfStd)

if __name__ == '__main__':
    suite = unittest.TestSuite()

    # ----- add all case ----- #
    loader = unittest.TestLoader()
    suite.addTests(loader.loadTestsFromTestCase(TestDnsVrfTimBrooks))

    # ----- add single case ----- #
    # suite.addTest(TestDnsVrfTimBrooks('test_Dns'))

    runner = unittest.TextTestRunner(verbosity=False)
    result = runner.run(suite)
        
    # 输出总结
    print("\n" + "=" * 60)
    print("测试总结:")
    print(f"  运行测试数: {result.testsRun}")
    print(f"  失败: {len(result.failures)}")
    print(f"  错误: {len(result.errors)}")
    print(f"  跳过: {len(result.skipped)}")
        
    # 如果有失败或错误，显示详细信息
    if result.failures:
        print("\n失败的测试:")
        for test, traceback in result.failures:
            print(f"  {test}:")
            for line in traceback.split('\n')[-3:]:  # 只显示最后几行
                print(f"    {line}")
        
    if result.errors:
        print("\n错误的测试:")
        for test, traceback in result.errors:
            print(f"  {test}:")
            for line in traceback.split('\n')[-3:]:
                print(f"    {line}")
        
    print("=" * 60)
        
    # 返回退出码
    sys.exit(0 if result.wasSuccessful() else 1)