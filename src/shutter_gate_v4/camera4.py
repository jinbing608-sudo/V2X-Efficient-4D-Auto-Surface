import torch,numpy as np,math
from types import SimpleNamespace as NS
from utils.graphics_utils import getProjectionMatrix2
from gaussian_renderer.local_renderer import render
def camera(K,extr,time=0.,capture=0.,device='cuda'):
 w,h=1920,1080;kc=K.copy();kc[:2,2]+=.5
 M=getProjectionMatrix2(.01,500.,kc,w,h);M[0,1]=2.*K[0,1]/w
 W=torch.as_tensor(extr.T.copy(),device=device,dtype=torch.float32)
 return NS(image_height=h,image_width=w,FoVx=2*math.atan(w*.5/K[0,0]),FoVy=2*math.atan(h*.5/K[1,1]),world_view_transform=W,full_proj_transform=W@M.T.to(device),camera_center=W.inverse()[3,:3],time=time,capture_time=capture)
pipe=NS(debug=False,compute_cov3D_python=False,convert_SHs_python=False)
