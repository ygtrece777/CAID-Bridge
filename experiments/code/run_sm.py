from hidden45 import *
import rescore45
for key in ['360','1700']:
 for j in (0,1):
  run(key,j);gc.collect();torch.cuda.empty_cache()
 rescore45.run(key);gc.collect();torch.cuda.empty_cache()
