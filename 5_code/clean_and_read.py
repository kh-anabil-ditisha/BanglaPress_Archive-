"""Clean one newspaper page photo and read its Bangla text, one column block at a time.

Use:  python clean_and_read.py photo.jpg [clockwise rotation: 0, 90, 180 or 270]
Needs: pip install opencv-python-headless numpy pytesseract, plus Tesseract with Bangla (tesseract-ocr-ben).
"""
import sys
import os; os.environ['OMP_THREAD_LIMIT']='1'
import cv2,numpy as np,pytesseract
cv2.setNumThreads(1)
def small(g, width=1200):
    s = width / g.shape[1]
    return cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else g

def even_light(g):
    """Divide by the paper background: removes shadows, yellowing and most stains."""
    q = cv2.resize(g, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA)
    k = max(15, min(q.shape) // 60) | 1
    bg = cv2.GaussianBlur(cv2.medianBlur(cv2.dilate(q, np.ones((k, k), np.uint8)), 21), (0, 0), k)
    return cv2.divide(g, cv2.resize(bg, (g.shape[1], g.shape[0])), scale=245)

def rotate(g, deg):
    h, w = g.shape
    return cv2.warpAffine(g, cv2.getRotationMatrix2D((w/2, h/2), deg, 1), (w, h),
                          flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

def skew_angle(g, limit=6):
    """Angle that makes the text rows sharpest (the Bangla headline, matra, helps here)."""
    t = small(g, 1000)
    b = cv2.adaptiveThreshold(t, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 15)
    h, w = b.shape; b[:h//20] = 0; b[-h//20:] = 0; b[:, :w//20] = 0; b[:, -w//20:] = 0
    def score(a):
        r = cv2.warpAffine(b, cv2.getRotationMatrix2D((w/2, h/2), a, 1), (w, h))
        p = r.sum(1, dtype=np.float64); return ((p[1:] - p[:-1]) ** 2).sum()
    best = max(np.arange(-limit, limit + .1, 0.5), key=score)
    return float(max(np.arange(best - .4, best + .41, 0.1), key=score))

def blocks(g,vc=61,hc=21,gh=130,gw=7):
    s=.5; t=cv2.resize(g,None,fx=s,fy=s,interpolation=cv2.INTER_AREA)
    b=cv2.adaptiveThreshold(t,255,cv2.ADAPTIVE_THRESH_MEAN_C,cv2.THRESH_BINARY_INV,41,18)
    v=cv2.morphologyEx(b,cv2.MORPH_OPEN,np.ones((45,1),np.uint8)); h=cv2.morphologyEx(b,cv2.MORPH_OPEN,np.ones((1,110),np.uint8))
    rules=cv2.dilate(v|h,np.ones((5,5),np.uint8)); c=cv2.subtract(b,rules)
    n,l,st,_=cv2.connectedComponentsWithStats(c,connectivity=8)
    keep=(st[:,3]>=6)&(st[:,3]<=60)&(st[:,2]<=230)&(st[:,4]>=20)&(st[:,2]>=5); keep[0]=False
    txt=(keep[l]*255).astype(np.uint8)
    gut=np.zeros_like(txt)                                   # long white gaps between columns, straight or slightly leaning
    for d in(-8,-4,0,4,8):
        k=np.zeros((gh,abs(d)+gw),np.uint8)
        for r in range(gh):
            x=int(round(abs(d)*r/(gh-1))); x=x if d>=0 else abs(d)-x; k[r,x:x+gw]=1
        gut|=cv2.morphologyEx(255-cv2.copyMakeBorder(txt,0,0,0,0,0),cv2.MORPH_OPEN,k)
    m=cv2.morphologyEx(txt,cv2.MORPH_CLOSE,np.ones((vc//2|1,1),np.uint8)); m[gut>0]=0
    m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((1,hc),np.uint8)); m[(rules>0)|((gut>0)&(txt==0))]=0
    m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((9,9),np.uint8))
    n,l,st,_=cv2.connectedComponentsWithStats(m,connectivity=4)
    return [(*map(int,st[i][:4]),i) for i in range(1,n) if st[i][2]>=60 and st[i][3]>=18 and st[i][4]>=2500],l,s
def rd(c,psm):
    d=pytesseract.image_to_data(c,lang='ben',config=f'--psm {psm}',output_type=pytesseract.Output.DICT); L={};C=[];sc=0
    for j,t in enumerate(d['text']):
        if t.strip():
            q=float(d['conf'][j]); L.setdefault((d['block_num'][j],d['par_num'][j],d['line_num'][j]),[]).append(t); C.append(q)
            if q>70: sc+=len(t)
    return '\n'.join(' '.join(v) for v in L.values()),(sum(C)/len(C) if C else 0),sc
def page(g,**kw):
    pad=8; bl,l,s=blocks(g,**kw); W=g.shape[1]*s; R=[]
    for x,y,w,h,i in sorted(bl,key=lambda b:(round(b[0]/(W*.05)),b[1])):
        ya,yb,xa,xb=max(0,y-pad),y+h+pad,max(0,x-pad),x+w+pad
        c=g[int(ya/s):int(yb/s),int(xa/s):int(xb/s)].copy(); mk=cv2.dilate((l[ya:yb,xa:xb]==i).astype(np.uint8),np.ones((15,15),np.uint8))
        c[cv2.resize(mk,(c.shape[1],c.shape[0]),interpolation=cv2.INTER_NEAREST)==0]=235
        t,q,sc=rd(c,6)
        if w>300 and h>60:
            a=rd(c,3); 
            if a[2]>sc: t,q,sc=a
        if sum('\u0980'<=z<='\u09ff' for z in t)<12 or q<45: continue
        R.append(dict(x=int(x/s),y=int(y/s),width=int(w/s),height=int(h/s),confidence=round(q,1),good=sc,text=t))
    return R


def clean(photo, rotation=0):
    g = cv2.imread(photo, 0)
    if rotation: g = cv2.rotate(g, {90: 0, 180: 1, 270: 2}[rotation])
    g = even_light(g); a = skew_angle(g)
    return rotate(g, a) if .2 <= abs(a) < 5.9 else g

if __name__ == '__main__':
    g = clean(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0)
    cv2.imwrite('cleaned.jpg', g, [1, 82])
    open('text.txt', 'w', encoding='utf8').write('\n\n'.join(r['text'] for r in page(g)))
    print('Saved cleaned.jpg and text.txt')
