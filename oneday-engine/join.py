import os,subprocess,glob
OUT=os.environ.get('OUT','out'); NAME=os.environ.get('NAME','final')
fs=sorted(glob.glob(f'{OUT}/s[0-9][0-9].mp4'))
open(f'{OUT}/list.txt','w').write(''.join(f"file '{os.path.abspath(f)}'\n" for f in fs))
subprocess.run(['ffmpeg','-y','-loglevel','error','-f','concat','-safe','0','-i',f'{OUT}/list.txt','-c','copy',f'{OUT}/joined.mp4'],check=True)
subprocess.run(['ffmpeg','-y','-loglevel','error','-i',f'{OUT}/joined.mp4','-i',f'{OUT}/audio.wav','-map','0:v','-map','1:a','-c:v','copy','-c:a','aac','-b:a','192k','-shortest',f'{OUT}/{NAME}.mp4'],check=True)
print('ok',f'{OUT}/{NAME}.mp4')
