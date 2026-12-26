from falcon45 import *
import rescore45
for j in (0,1):
 if not Path(name('7000',j)+'.json').exists():
  encode(j,['base','inst'][j]);gc.collect();torch.cuda.empty_cache()
rescore45.run('7000')
