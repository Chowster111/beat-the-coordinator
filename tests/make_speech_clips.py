import sherpa_onnx as so,numpy as np
T='data/vits-piper-en_US-ryan-medium';c=so.OfflineTtsConfig(model=so.OfflineTtsModelConfig(vits=so.OfflineTtsVitsModelConfig(model=T+'/en_US-ryan-medium.onnx',tokens=T+'/tokens.txt',data_dir=T+'/espeak-ng-data'),num_threads=3));tts=so.OfflineTts(c)
S=["Third and one for Detroit. Goff in the shotgun, Gibbs to his left.","Eight in the box for the Giants, and they are showing zone coverage.","Phillips on Saint Brown out wide, man to man.","Andru Phillips lined up across from Jameson Williams.","LaPorta covered by Reese on the near side.","Amon-Ra Saint Brown is shaken up on the play.","Detroit goes no huddle, Goff under center."]
def rs(x,r):n=int(len(x)*16000/r);return np.interp(np.arange(n)*r/16000,np.arange(len(x)),x)
np.savez('data/clips.npz',*[rs(np.array(a.samples),a.sample_rate) for a in(tts.generate(s,speed=1.15) for s in S)])
