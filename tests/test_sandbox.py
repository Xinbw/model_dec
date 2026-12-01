"""Security policy tests with mocks, not proof of actual Docker isolation."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from app import sandbox

class SandboxTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.inp, self.out = root / 'input', root / 'output'
        self.inp.mkdir(mode=0o700); self.out.mkdir(mode=0o700)
        (self.inp / 'job.json').write_text('{}')
        self.sockpath = root / 'docker.sock'
        self.sockpath.touch()
        # The environment disallows even AF_UNIX sockets; use an explicitly
        # mocked type check. This does not prove a real socket is available.
        self.socket_type_patch = patch.object(sandbox.stat, 'S_ISSOCK', return_value=True)
        self.socket_type_patch.start()
        self.image = 'sha256:' + 'a' * 64
        self.cfg = sandbox.SandboxConfig(self.image, self.inp, self.out, docker_socket=self.sockpath)
    def tearDown(self):
        self.socket_type_patch.stop(); self.temp.cleanup()
    def inspect(self):
        c=self.cfg
        return [{'Image':self.image,
            'Config':{'User':f'{c.uid}:{c.gid}','Entrypoint':['/usr/local/bin/python'],
                'Cmd':['-I','-m','app.worker','/work/input/job.json','/work/output']},
            'HostConfig':{'NetworkMode':'none','ReadonlyRootfs':True,'Privileged':False,
                'CapAdd':None,'CapDrop':['ALL'],'SecurityOpt':['no-new-privileges=true'],
                'Memory':c.memory_bytes,'MemorySwap':c.memory_bytes,'PidsLimit':c.pids_limit,
                'NanoCpus':int(c.cpus*1_000_000_000),'Tmpfs':{'/tmp':'rw,noexec,nosuid,nodev,size=268435456'}},
            'Mounts':[{'Destination':'/work/input','Source':str(self.inp),'RW':False},
                      {'Destination':'/work/output','Source':str(self.out),'RW':True}]}]
    def test_missing_docker_refuses_execution(self):
        with patch.object(sandbox.shutil,'which',return_value=None), patch.object(sandbox,'_command') as command:
            with self.assertRaises(sandbox.SandboxUnavailable): sandbox.run_in_sandbox(self.cfg)
            command.assert_not_called()
    def test_rejects_mutable_image_and_overlapping_mounts(self):
        with self.assertRaises(sandbox.SandboxError):
            sandbox._check_config(sandbox.SandboxConfig('latest',self.inp,self.out,docker_socket=self.sockpath))
        with self.assertRaises(sandbox.SandboxError):
            sandbox._check_config(sandbox.SandboxConfig(self.image,self.inp.parent,self.out,docker_socket=self.sockpath))
    def test_policy_has_fixed_worker_and_security_flags(self):
        args=sandbox._create_args(self.cfg,self.inp,self.out,'test')
        for flag in ('--network=none','--read-only','--cap-drop=ALL','--security-opt=no-new-privileges=true','AI_TRUST_ISOLATED_WORKER=1'):
            self.assertIn(flag,args)
        self.assertIn(f'type=bind,src={self.inp},dst=/work/input,readonly',args)
        self.assertEqual(args[-5:],['-I','-m','app.worker','/work/input/job.json','/work/output'])
        self.assertNotIn('--privileged',args)
    def test_inspection_rejects_unsafe_input(self):
        data=self.inspect(); sandbox._verify_container(data,self.cfg,self.inp,self.out)
        data[0]['Mounts'][0]['RW']=True
        with self.assertRaises(sandbox.SandboxError): sandbox._verify_container(data,self.cfg,self.inp,self.out)
    def test_unsafe_container_never_starts(self):
        cid='b'*64; data=self.inspect(); data[0]['HostConfig']['NetworkMode']='host'; actions=[]
        def fake(docker,sock,args,*,timeout,capture=True):
            actions.append(args[0])
            if args[0]=='create': return subprocess.CompletedProcess(args,0,cid,'')
            if args[0]=='inspect': return subprocess.CompletedProcess(args,0,json.dumps(data),'')
            if args[0]=='rm': return subprocess.CompletedProcess(args,0,'','')
            raise AssertionError('unsafe container started')
        with patch.object(sandbox.shutil,'which',return_value='/usr/bin/docker'), patch.object(sandbox,'_mandatory_daemon_checks'), patch.object(sandbox,'_command',side_effect=fake):
            with self.assertRaises(sandbox.SandboxError): sandbox.run_in_sandbox(self.cfg)
        self.assertEqual(actions,['create','inspect','rm'])
    def test_timeout_removes_container(self):
        cid='c'*64; actions=[]
        def fake(docker,sock,args,*,timeout,capture=True):
            actions.append(args[0])
            if args[0]=='create': return subprocess.CompletedProcess(args,0,cid,'')
            if args[0]=='inspect': return subprocess.CompletedProcess(args,0,json.dumps(self.inspect()),'')
            if args[0]=='start':
                self.assertFalse(capture); raise sandbox.SandboxTimeout('deadline')
            if args[0]=='rm': return subprocess.CompletedProcess(args,0,'','')
            raise AssertionError(args)
        with patch.object(sandbox.shutil,'which',return_value='/usr/bin/docker'), patch.object(sandbox,'_mandatory_daemon_checks'), patch.object(sandbox,'_command',side_effect=fake):
            with self.assertRaises(sandbox.SandboxTimeout): sandbox.run_in_sandbox(self.cfg)
        self.assertEqual(actions,['create','inspect','start','rm'])
    def test_no_cgroup_swap_control_is_rejected(self):
        info={'SecurityOptions':['name=seccomp,profile=default'],'MemoryLimit':True,
              'SwapLimit':False,'CPUCfsQuota':True,'PidsLimit':True}
        with patch.object(sandbox,'_command',return_value=subprocess.CompletedProcess([],0,json.dumps(info),'')):
            with self.assertRaises(sandbox.SandboxUnavailable): sandbox._mandatory_daemon_checks('/usr/bin/docker',self.sockpath,self.image)

if __name__=='__main__': unittest.main()
