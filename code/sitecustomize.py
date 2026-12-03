"""Enforce persistent-write isolation for AgriPSMNet Python processes."""
import os,sys
if os.environ.get('AGRI_WRITE_GUARD')=='1':
    root=os.path.realpath(os.environ['AGRIPSMNET_ROOT'])
    def allowed(path):
        if isinstance(path,int) or path is None:return
        raw=os.fsdecode(path)
        if raw in ('/dev/null','/dev/tty'):return
        full=os.path.realpath(raw)
        if full!=root and not full.startswith(root+os.sep):raise PermissionError('AgriPSMNet write boundary: '+full)
    def guard(event,args):
        if event=='open':
            path,mode,flags=args
            if (mode and any(c in mode for c in 'wax+')) or (flags and flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND)):allowed(path)
        elif event in ('os.mkdir','os.remove','os.rmdir','os.chmod','os.chown','os.utime','os.chdir','shutil.rmtree'):allowed(args[0])
        elif event in ('os.rename','os.replace','os.link'):
            allowed(args[0]);allowed(args[1])
        elif event=='os.symlink':
            allowed(args[1]);allowed(os.path.join(os.path.dirname(os.fsdecode(args[1])),os.fsdecode(args[0])))
    sys.addaudithook(guard)
