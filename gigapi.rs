//! Exact Chudnovsky engine specialized for this M4 Pro: CPU, SME, and Metal.
//! No external crates. macOS pthread workers; GIGAPI_THREADS overrides the
//! measured default scheduling budget of 16 on the 12-core M4 Pro.
//! rustc gigapi.rs --edition=2024 -O -C target-cpu=native -C codegen-units=1 -C panic=abort -o gigapi
//! Usage: ./gigapi DIGITS [OUTPUT_FILE] ; ./gigapi test
//! Primary research metric: ./gigapi sum DIGITS (decimal-equivalent target).
//! This evaluates the exact series with root P/Q kept factored, excluding
//! root construction, final division, decimal conversion and file output.
//! Communication efficiency is the primary metric. The ~200-line final-file
//! target is not yet met by this implementation and its validation harness.
//! Microbenchmarks: bench-kernels, bench-memory, bench-sme, bench-metal.
//! SME handles 100..112-limb balanced products by default; GIGAPI_SME=0
//! disables it. Metal is selected automatically from 10 million digits when
//! accessible. GIGAPI_GPU=0 forces CPU; =1 requires GPU even at small sizes.
//! GIGAPI_GPU_MIN_LOG overrides the measured minimum transform size.
//! Research switches: GIGAPI_FACTORED=0 selects the original materialized
//! splitting graph; GIGAPI_PELL=1 selects exact Pell-based root construction;
//! GIGAPI_LINEAR_NTT=1 disables exact cyclic tail recovery.
//! Timed total includes sieve, splitting, reconstruction, certification and
//! decimal preparation. Process startup, thread configuration, reporting,
//! final result destruction and optional file output are outside that timer.
//! gpu_init is reported separately; include it in cold end-to-end comparisons.
//! Source study: gpupi de4c1726250c89fe9bc364ccd007966b084a82b8
//! (pi_bs_gpu.cu, generate_common_factors.py, batch_mul_ntt.cu, ntt_mod96.cuh,
//! pi_device_memory.h and benchmark scripts); y-cruncher binary-splitting
//! and multiplication internals; GMP mpn/generic/mul.c; FLINT fft_small
//! plan.c, mpn_mul.c, mpn_mul_shared.c and sd_fft.c. The kernels below
//! implement the stated integer identities independently; only OS frameworks
//! are linked, with no external multiprecision library.
#![no_std]
#![no_main]
extern crate alloc;
use alloc::{vec, vec::Vec};
use core::{alloc::{GlobalAlloc, Layout}, cmp::Ordering, ffi::{c_char,c_int,c_void,CStr}, panic::PanicInfo, ptr, sync::atomic::{AtomicUsize, Ordering as AO}};

#[cfg_attr(target_os="macos", link(name="System"))]
#[cfg_attr(not(target_os="macos"), link(name="c"))]
unsafe extern "C" {
    fn pthread_create(t:*mut Thread,attr:*const c_void,start:extern "C" fn(*mut c_void)->*mut c_void,arg:*mut c_void)->c_int;
    fn pthread_join(t:Thread,result:*mut *mut c_void)->c_int;
    fn getenv(name:*const c_char)->*const c_char;
    fn posix_memalign(p:*mut *mut c_void, alignment:usize, size:usize)->c_int;
    fn free(p:*mut c_void);
    fn abort()->!;
    fn puts(s:*const c_char)->c_int;
    fn printf(s:*const c_char,...)->c_int;
    fn fflush(stream:*mut c_void)->c_int;
    fn fopen(name:*const c_char,mode:*const c_char)->*mut c_void;
    fn fwrite(p:*const c_void,size:usize,n:usize,stream:*mut c_void)->usize;
    fn fclose(stream:*mut c_void)->c_int;
    #[cfg(target_os="macos")] fn mach_absolute_time()->u64;
    #[cfg(target_os="macos")] fn mach_timebase_info(t:*mut Timebase)->c_int;
    #[cfg(not(target_os="macos"))] fn clock_gettime(id:c_int,t:*mut Timespec)->c_int;
}
struct SystemAlloc;
unsafe impl GlobalAlloc for SystemAlloc {
    unsafe fn alloc(&self,l:Layout)->*mut u8 {
        let mut p=ptr::null_mut();
        if unsafe{posix_memalign(&mut p,l.align().max(8),l.size().max(1))}==0 {p.cast()} else {ptr::null_mut()}
    }
    unsafe fn dealloc(&self,p:*mut u8,_:Layout){unsafe{free(p.cast())}}
}
#[global_allocator] static ALLOC:SystemAlloc=SystemAlloc;
// Prebuilt liballoc may retain an unwinding personality reference even in an
// abort-only no_std executable. Never attempt to unwind through this program.
#[cfg(not(panic = "abort"))]
compile_error!("gigapi requires -C panic=abort");
#[unsafe(no_mangle)]
pub extern "C" fn rust_eh_personality() -> ! {
    unsafe { abort() }
}
#[panic_handler] fn panic(info: &PanicInfo<'_>)->! {unsafe{puts(c"gigapi: arithmetic assertion failed or allocation failed".as_ptr());if let Some(l)=info.location(){printf(c"at %.*s:%u\n".as_ptr(),l.file().len()as c_int,l.file().as_ptr().cast::<c_char>(),l.line());}fflush(ptr::null_mut());abort()}}
#[cfg(target_os="macos")]
#[repr(C)] struct Timebase{numer:u32,denom:u32}
#[cfg(not(target_os="macos"))]
#[repr(C)] struct Timespec{sec:i64,nsec:i64}
fn now()->f64 {
    #[cfg(target_os="macos")] {let mut t=Timebase{numer:0,denom:0};assert!(unsafe{mach_timebase_info(&mut t)}==0&&t.denom!=0);(unsafe{mach_absolute_time()}) as f64*t.numer as f64/t.denom as f64*1e-9}
    #[cfg(not(target_os="macos"))] {let mut t=Timespec{sec:0,nsec:0};assert!(unsafe{clock_gettime(1,&mut t)}==0);t.sec as f64+t.nsec as f64*1e-9}
}
fn say(s:&CStr){unsafe{puts(s.as_ptr());fflush(ptr::null_mut());}}

// Bounded fork/join. A borrowed stack job is always joined before returning.
// No detached threads or pointer sharing between arithmetic buffers.
#[cfg(target_os="macos")] type Thread=*mut c_void;
#[cfg(not(target_os="macos"))] type Thread=usize;
static SLOTS:AtomicUsize=AtomicUsize::new(0);
static THREADS:AtomicUsize=AtomicUsize::new(1);
static RADIX2:core::sync::atomic::AtomicBool=core::sync::atomic::AtomicBool::new(false);
static FACTORED:core::sync::atomic::AtomicBool=core::sync::atomic::AtomicBool::new(true);
static PELL:core::sync::atomic::AtomicBool=core::sync::atomic::AtomicBool::new(false);
static CYCLIC:core::sync::atomic::AtomicBool=core::sync::atomic::AtomicBool::new(true);
static SME_JOBS:AtomicUsize=AtomicUsize::new(0);
static SME_ENABLED:core::sync::atomic::AtomicBool=core::sync::atomic::AtomicBool::new(false);
struct Job<F,R>{f:Option<F>,result:Option<R>}
extern "C" fn worker<F:FnOnce()->R+Send,R:Send>(p:*mut c_void)->*mut c_void {
    let j=p.cast::<Job<F,R>>();
    // Borrow disjoint fields, not the whole job: pthread_join synchronizes completion.
    let f=unsafe{(&mut (*j).f).take().unwrap()};let result=f();
    unsafe{(*j).result=Some(result);}ptr::null_mut()
}
fn fork<F,G,R,S>(enabled:bool,f:F,g:G)->(R,S)
where F:FnOnce()->R+Send,G:FnOnce()->S,R:Send {
    if !enabled || SLOTS.try_update(AO::AcqRel,AO::Relaxed,|x|x.checked_sub(1)).is_err(){return(f(),g())}
    let mut job=Job{f:Some(f),result:None};
    let mut thread:Thread=unsafe{core::mem::zeroed()};
    let rc=unsafe{pthread_create(&mut thread,ptr::null(),worker::<F,R>,(&mut job as *mut Job<F,R>).cast())};
    if rc!=0 {SLOTS.fetch_add(1,AO::Release);return(job.f.take().unwrap()(),g())}
    let y=g();
    assert_eq!(unsafe{pthread_join(thread,ptr::null_mut())},0);
    SLOTS.fetch_add(1,AO::Release);(job.result.take().unwrap(),y)
}
fn init_threads(){
    let p=unsafe{getenv(c"GIGAPI_THREADS".as_ptr())};
    let n=if p.is_null(){16}else{let b=unsafe{CStr::from_ptr(p)}.to_bytes();let mut n=0usize;for &c in b{assert!(c.is_ascii_digit());n=n.saturating_mul(10).saturating_add((c-b'0')as usize);}n.clamp(1,16)};
    THREADS.store(n,AO::Relaxed);SLOTS.store(n-1,AO::Relaxed);
    let r=unsafe{getenv(c"GIGAPI_RADIX2".as_ptr())};RADIX2.store(!r.is_null()&&unsafe{CStr::from_ptr(r)}.to_bytes()==b"1",AO::Relaxed);
    let r=unsafe{getenv(c"GIGAPI_FACTORED".as_ptr())};FACTORED.store(r.is_null()||unsafe{CStr::from_ptr(r)}.to_bytes()!=b"0",AO::Relaxed);
    let r=unsafe{getenv(c"GIGAPI_PELL".as_ptr())};PELL.store(!r.is_null()&&unsafe{CStr::from_ptr(r)}.to_bytes()==b"1",AO::Relaxed);
    let r=unsafe{getenv(c"GIGAPI_LINEAR_NTT".as_ptr())};CYCLIC.store(r.is_null()||unsafe{CStr::from_ptr(r)}.to_bytes()!=b"1",AO::Relaxed);
    let r=unsafe{getenv(c"GIGAPI_SME".as_ptr())};SME_ENABLED.store(r.is_null()||unsafe{CStr::from_ptr(r)}.to_bytes()!=b"0",AO::Relaxed);
}

// Canonical little-endian radix 10^9. Empty vector represents zero.
const B:u64=1_000_000_000;
const A:u64=13_591_409;
const C:u64=10_939_058_860_032_000;
const K:u64=426_880;
const LIN:u64=545_140_134;
const GUARD:usize=32;
const SCHOOL:usize=24;
const NTT_CUT:usize=256; // provisional, not tuned
#[derive(Clone,Debug,PartialEq,Eq)] struct Big(Vec<u32>);
impl Big {
    fn zero()->Self{Self(Vec::new())}
    fn one()->Self{Self::from(1)}
    fn from(mut x:u128)->Self{let mut a=Vec::new();while x!=0{a.push((x%B as u128)as u32);x/=B as u128;}Self(a)}
    fn new(mut a:Vec<u32>)->Self{while a.last()==Some(&0){a.pop();}Self(a)}
    fn n(&self)->usize{self.0.len()}
    fn is_zero(&self)->bool{self.0.is_empty()}
    fn cmp(&self,b:&Self)->Ordering{self.n().cmp(&b.n()).then_with(||self.0.iter().rev().cmp(b.0.iter().rev()))}
    fn add(&self,b:&Self)->Self{let n=self.n().max(b.n());let mut a=Vec::with_capacity(n+1);let mut c=0u64;for i in 0..n{let x=self.0.get(i).copied().unwrap_or(0)as u64+b.0.get(i).copied().unwrap_or(0)as u64+c;a.push((x%B)as u32);c=x/B;}if c!=0{a.push(c as u32)}Self(a)}
    fn sub(&self,b:&Self)->Self{assert!(self.cmp(b)!=Ordering::Less);let mut a=Vec::with_capacity(self.n());let mut c=0i64;for i in 0..self.n(){let mut x=self.0[i]as i64-b.0.get(i).copied().unwrap_or(0)as i64-c;c=(x<0)as i64;x+=c*B as i64;a.push(x as u32);}assert!(c==0);Self::new(a)}
    fn mul_small(&self,b:u64)->Self{if b==0||self.is_zero(){return Self::zero()}let mut a=Vec::with_capacity(self.n()+3);if b<=B{let mut c=0u64;for &x in &self.0{let t=x as u64*b+c;a.push((t%B)as u32);c=t/B;}if c!=0{a.push(c as u32);}return Self(a)}let mut c=0u128;for &x in &self.0{let t=x as u128*b as u128+c;a.push((t%B as u128)as u32);c=t/B as u128;}while c!=0{a.push((c%B as u128)as u32);c/=B as u128;}Self(a)}
    fn div_small(&self,b:u64)->(Self,u64){assert!(b!=0);let mut a=vec![0;self.n()];if b<=B{let mut r=0u64;for i in (0..self.n()).rev(){let t=r*B+self.0[i]as u64;a[i]=(t/b)as u32;r=t%b;}return(Self::new(a),r)}let mut r=0u128;for i in (0..self.n()).rev(){let t=r*B as u128+self.0[i]as u128;a[i]=(t/b as u128)as u32;r=t%b as u128;}(Self::new(a),r as u64)}
    fn low(&self,k:usize)->Self{Self::new(self.0[..k.min(self.n())].to_vec())}
    fn drop_low(&self,k:usize)->Self{Self(self.0[k.min(self.n())..].to_vec())}
    fn shl(&self,k:usize)->Self{if self.is_zero(){return Self::zero()}let mut v=vec![0;k];v.extend_from_slice(&self.0);Self(v)}
    fn pow10(k:usize)->Self{Self::from(10u128.pow((k%9)as u32)).shl(k/9)}
    fn ceil_drop(&self,k:usize)->Self{let q=self.drop_low(k);if self.0[..k.min(self.n())].iter().any(|&x|x!=0){q.add(&Self::one())}else{q}}
    fn as_u128(&self)->u128{self.0.iter().rev().fold(0u128,|r,&x|r.checked_mul(B as u128).unwrap().checked_add(x as u128).unwrap())}
    fn mul(&self,b:&Self)->Self{
        if self.is_zero()||b.is_zero(){return Self::zero()}
        // Radix powers are exact exponent metadata at this call boundary.
        // In particular, Q contains large known powers of ten. Do not send
        // their zero limbs through Karatsuba or an NTT.
        let za=self.0.iter().position(|&x|x!=0).unwrap();let zb=b.0.iter().position(|&x|x!=0).unwrap();
        if za>0&&zb>0{return self.drop_low(za).mul(&b.drop_low(zb)).shl(za+zb)}
        if za>0{return self.drop_low(za).mul(b).shl(za)}
        if zb>0{return self.mul(&b.drop_low(zb)).shl(zb)}
        let (a,b)=if self.n()>=b.n(){(self,b)}else{(b,self)};
        #[cfg(all(target_arch="aarch64",target_os="macos"))]
        if b.n()>=100&&a.n()<=112&&SME_ENABLED.load(AO::Relaxed){SME_JOBS.fetch_add(1,AO::Relaxed);return sme_mul(a,b)}
        if b.n()<=SCHOOL{return if b.n()>=8{comba(a,b)}else{school(a,b)}}
        if a.n()>=3*b.n() && b.n()>=SCHOOL*2 {
            let mut out=vec![0u32;a.n()+b.n()+1];
            for (i,chunk) in a.0.chunks(b.n()).enumerate(){let z=Self::new(chunk.to_vec()).mul(b);add_at(&mut out,&z,i*b.n());}
            return Self::new(out)
        }
        if a.n()>=NTT_CUT{return ntt_mul(a,b)}
        let h=a.n()/2;
        let a0=a.low(h);let a1=a.drop_low(h);let b0=b.low(h);let b1=b.drop_low(h);
        let z0=a0.mul(&b0);let z2=a1.mul(&b1);
        let z1=a0.add(&a1).mul(&b0.add(&b1)).sub(&z0).sub(&z2);
        {let mut out=vec![0;a.n()+b.n()+1];add_at(&mut out,&z0,0);add_at(&mut out,&z1,h);add_at(&mut out,&z2,2*h);Self::new(out)}
    }
    fn div_rem(&self,b:&Self)->(Self,Self){
        assert!(!b.is_zero());if self.cmp(b)==Ordering::Less{return (Self::zero(),self.clone())}
        if b.n()==1{let(q,r)=self.div_small(b.0[0]as u64);return(q,Self::from(r as u128))}
        if self.n()<=4 {let a=self.as_u128();let b=b.as_u128();return(Self::from(a/b),Self::from(a%b))}
        // Normalize the divisor's leading digit to at least B/2, without growing its length.
        let f=B/(1+*b.0.last().unwrap()as u64);
        let v=b.mul_small(f);let u=self.mul_small(f);let n=v.n();assert!(n==b.n()&&*v.0.last().unwrap()as u64>=B/2);
        let k=(u.n()-n+2).max(2);
        let x=reciprocal(&v,k);
        let mut q=u.mul(&x).drop_low(n+k);
        let mut r=u.sub(&q.mul(&v));
        if r.cmp(&v)!=Ordering::Less{r=r.sub(&v);q=q.add(&Self::one());}
        assert!(r.cmp(&v)==Ordering::Less);
        let (r,rem)=r.div_small(f);assert!(rem==0);(q,r)
    }
    fn sqrt(&self)->Self{self.sqrt_rem().0}
    // Divide-and-conquer sqrt with exact remainder. Choose m so the high root
    // is >= B^m, guaranteeing at most one downward correction.
    fn sqrt_rem(&self)->(Self,Self){
        if self.n()<=4 {
            let a=self.as_u128();if a==0{return (Self::zero(),Self::zero())}
            let mut x=1u128<<((128-a.leading_zeros()+1)/2);
            loop{let y=(x+a/x)/2;if y>=x{return (Self::from(x),Self::from(a-x*x))}x=y;}
        }
        let m=(self.n()-1)/4;
        let (s,r)=self.drop_low(2*m).sqrt_rem();
        let top=r.shl(m).add(&self.drop_low(m).low(m));
        let (q,u)=top.div_rem(&s.mul_small(2));
        let x=s.shl(m).add(&q);
        let lhs=u.shl(m).add(&self.low(m));
        let rhs=q.square();
        if lhs.cmp(&rhs)!=Ordering::Less{return (x,lhs.sub(&rhs))}
        let y=x.sub(&Self::one());
        let correction=y.mul_small(2).add(&Self::one());
        let rem=correction.sub(&rhs.sub(&lhs));
        (y,rem)
    }
    fn square(&self)->Self{
        if self.n()<NTT_CUT{return self.mul(self)}
        let z=self.0.iter().position(|&x|x!=0).unwrap();if z>0{return self.drop_low(z).square().shl(2*z)}
        ntt_mul(self,self)
    }
    fn text(&self)->Vec<u8>{if self.is_zero(){return vec![b'0']}let mut a=Vec::with_capacity(self.n()*9);for (i,&v)in self.0.iter().rev().enumerate(){let mut b=[b'0';9];let mut x=v;for j in (0..9).rev(){b[j]+= (x%10)as u8;x/=10;}let start=if i==0{b.iter().position(|&x|x!=b'0').unwrap()}else{0};a.extend_from_slice(&b[start..]);}a}
}
fn add_at(out:&mut[u32],v:&Big,offset:usize){let mut c=0u64;for(i,&x)in v.0.iter().enumerate(){let z=out[offset+i]as u64+x as u64+c;out[offset+i]=(z%B)as u32;c=z/B;}let mut i=offset+v.n();while c!=0{let z=out[i]as u64+c;out[i]=(z%B)as u32;c=z/B;i+=1;}}
fn school(a:&Big,b:&Big)->Big{let mut v=vec![0u32;a.n()+b.n()];for(i,&x)in a.0.iter().enumerate(){let mut c=0u64;for(j,&y)in b.0.iter().enumerate(){let t=x as u64*y as u64+v[i+j]as u64+c;v[i+j]=(t%B)as u32;c=t/B;}v[i+b.n()]=c as u32;}Big::new(v)}
// Column accumulation normalizes once per output limb, rather than once per
// partial product. For the basecase min(n,m)<=SCHOOL, each column plus carry
// is < (SCHOOL+1)*B^2 < 2^65, safely inside u128. The compiler emits UMULL
// and ADDS/CINC for the dot product on this M4 Pro; no handwritten asm needed.
fn comba(a:&Big,b:&Big)->Big{
    if a.is_zero()||b.is_zero(){return Big::zero()}
    let mut v=Vec::with_capacity(a.n()+b.n());let mut carry=0u128;
    for k in 0..a.n()+b.n()-1{
        let lo=(k+1).saturating_sub(b.n());let hi=a.n().min(k+1);
        let mut sum=carry;for i in lo..hi{sum+=a.0[i]as u128*b.0[k-i]as u128;}
        v.push((sum%B as u128)as u32);carry=sum/B as u128;
    }
    assert!(carry<B as u128);if carry!=0{v.push(carry as u32)}Big::new(v)
}
// x/B^k <= v^(-1)*B^n, with error < 5/B^k (k=2) or < 2/B^k (k>2).
// Each Newton step uses an upward-rounded leading window of the divisor.
fn reciprocal(v:&Big,k:usize)->Big{
    let n=v.n();assert!(n>=2&&k>=2);
    let hi=v.drop_low(n-2).as_u128()+1;
    let mut x=Big::from((B as u128).pow(4)/hi);
    let mut p=2;
    while p<k {
        let next=(2*p-1).min(k);let s=n.min(next+1);
        let upper=if s==n{v.clone()}else{v.ceil_drop(n-s)};
        // Algebraically identical to 2*x - x*x*v, but multiply the
        // small residual instead of forming the full triple product.
        let scale=Big::one().shl(s+p);
        let vx=x.mul(&upper);
        let shifted=x.shl(next-p);
        let cut=s+2*p-next;
        x=if scale.cmp(&vx)!=Ordering::Less {
            shifted.add(&x.mul(&scale.sub(&vx)).drop_low(cut))
        }else{
            shifted.sub(&x.mul(&vx.sub(&scale)).ceil_drop(cut))
        };
        p=next;
    }x
}

// Exact convolution: use radix 10^6 when the coefficient bound permits, otherwise radix 10^3.
// Goldilocks prime, forward DIF and inverse DIT; no bit reversal pass.
const P:u64=0xffff_ffff_0000_0001;
const EPS:u64=0xffff_ffff;
#[inline(always)]const fn madd(a:u64,b:u64)->u64{if a>=P-b{a-(P-b)}else{a+b}}
#[inline(always)]const fn msub(a:u64,b:u64)->u64{if a>=b{a-b}else{P-(b-a)}}
#[inline(always)]const fn mmul(a:u64,b:u64)->u64{let x=a as u128*b as u128;let lo=x as u64;let hi=(x>>64)as u64;let lo=if lo>=P{lo-P}else{lo};madd(msub(lo,hi>>32),(hi&EPS)*EPS)}
const fn mpow(mut a:u64,mut e:u64)->u64{let mut r=1;while e!=0{if e&1!=0{r=mmul(r,a)}a=mmul(a,a);e>>=1;}r}
// Recursive DIF/DIT traversal keeps small subtrees cache-local. Independent
// butterfly ranges and subtrees use the same bounded worker budget.
const PAR_NTT:usize=1<<17;
// Queried M4 Pro: P/E L1D=128/64 KiB; reported P/E L2=16/4 MiB.
// A leaf owns 32 KiB of coefficients and reads 16 KiB of compact roots.
// Finish every local stage before leaving this 48 KiB working set; leave
// 16 KiB headroom on E cores. Cache placement remains hardware-controlled.
const M4_E_L1_BYTES:usize=64<<10;
const CACHE_LEAF:usize=4096;
const _:()=assert!(CACHE_LEAF*8*3/2<=M4_E_L1_BYTES*3/4);
// Compile-time roots eliminate sparse global-table loads inside each leaf.
static LEAF_TW:[u64;CACHE_LEAF/2]={
    let mut t=[0;CACHE_LEAF/2];let w=mpow(7,(P-1)/CACHE_LEAF as u64);
    let mut i=0;let mut z=1;while i<t.len(){t[i]=z;z=mmul(z,w);i+=1;}t
};
fn butterfly(x:&mut[u64],y:&mut[u64],t:&[u64],step:usize,start:usize,inverse:bool){
    if x.len()>=PAR_NTT {
        let m=x.len()/2;let (xl,xr)=x.split_at_mut(m);let(yl,yr)=y.split_at_mut(m);
        fork(true,||butterfly(xl,yl,t,step,start,inverse),||butterfly(xr,yr,t,step,start+m,inverse));return
    }
    for j in 0..x.len(){let k=(start+j)*step;let u=x[j];let v=y[j];
        if inverse{let v=if k==0{v}else{mmul(v,P-t[t.len()-k])};x[j]=madd(u,v);y[j]=msub(u,v);}
        else{x[j]=madd(u,v);let d=msub(u,v);y[j]=if k==0{d}else{mmul(d,t[k])};}
    }
}
fn fntt2(a:&mut[u64],t:&[u64]){let n=a.len();if n<=1024{let mut k=n;while k>=2{let step=2*t.len()/k;for block in a.chunks_exact_mut(k){let(x,y)=block.split_at_mut(k/2);butterfly(x,y,t,step,0,false);}k/=2;}return}let step=2*t.len()/n;let(x,y)=a.split_at_mut(n/2);butterfly(x,y,t,step,0,false);fork(n>=PAR_NTT,||fntt2(x,t),||fntt2(y,t));}
fn intt2(a:&mut[u64],t:&[u64]){let n=a.len();if n<=1024{let mut k=2;while k<=n{let step=2*t.len()/k;for block in a.chunks_exact_mut(k){let(x,y)=block.split_at_mut(k/2);butterfly(x,y,t,step,0,true);}k*=2;}return}let step=2*t.len()/n;let(x,y)=a.split_at_mut(n/2);fork(n>=PAR_NTT,||intt2(x,t),||intt2(y,t));butterfly(x,y,t,step,0,true);}

// Radix-4 DIF/DIT keeps the exact binary bit-reversed spectrum layout.
// Goldilocks' positive primitive fourth root is 2^48. Fold two stages
// together while each quartet is resident in registers.
#[inline(always)]fn tw(t:&[u64],k:usize)->u64{if k<t.len(){t[k]}else{P-t[k-t.len()]}}
#[inline(always)]fn itw(t:&[u64],k:usize)->u64{if k==0{1}else{tw(t,2*t.len()-k)}}
#[inline(always)]fn mul_i(a:u64)->u64{mmul(a,1u64<<48)}
fn quad(a:&mut[u64],b:&mut[u64],c:&mut[u64],d:&mut[u64],t:&[u64],step:usize,start:usize,inverse:bool){
    if a.len()>=PAR_NTT {
        let m=a.len()/2;let(al,ar)=a.split_at_mut(m);let(bl,br)=b.split_at_mut(m);let(cl,cr)=c.split_at_mut(m);let(dl,dr)=d.split_at_mut(m);
        fork(true,||quad(al,bl,cl,dl,t,step,start,inverse),||quad(ar,br,cr,dr,t,step,start+m,inverse));return
    }
    for j in 0..a.len(){let k=(start+j)*step;
        if inverse {
            let u=a[j];let v=if k==0{b[j]}else{mmul(b[j],itw(t,2*k))};
            let x=if k==0{c[j]}else{mmul(c[j],itw(t,k))};let y=if k==0{d[j]}else{mmul(d[j],itw(t,3*k))};
            let p=madd(u,v);let q=msub(u,v);let r=madd(x,y);let z=msub(0,mul_i(msub(x,y)));
            a[j]=madd(p,r);c[j]=msub(p,r);b[j]=madd(q,z);d[j]=msub(q,z);
        }else{
            let p=madd(a[j],c[j]);let q=msub(a[j],c[j]);let r=madd(b[j],d[j]);let z=mul_i(msub(b[j],d[j]));
            let u=msub(p,r);let v=madd(q,z);let w=msub(q,z);
            a[j]=madd(p,r);b[j]=if k==0{u}else{mmul(u,tw(t,2*k))};c[j]=if k==0{v}else{mmul(v,tw(t,k))};d[j]=if k==0{w}else{mmul(w,tw(t,3*k))};
        }
    }
}
fn quad_block(a:&mut[u64],t:&[u64],inverse:bool){let n=a.len();let(ab,cd)=a.split_at_mut(n/2);let(a,b)=ab.split_at_mut(n/4);let(c,d)=cd.split_at_mut(n/4);quad(a,b,c,d,t,2*t.len()/n,0,inverse);}
fn fntt4(a:&mut[u64],t:&[u64]){
    let n=a.len();if n<=CACHE_LEAF {let t=&LEAF_TW[..];let mut k=n;while k>=4{for block in a.chunks_exact_mut(k){quad_block(block,t,false);}k/=4;}if k==2{for block in a.chunks_exact_mut(2){let(x,y)=block.split_at_mut(1);butterfly(x,y,t,t.len(),0,false);}}return}
    quad_block(a,t,false);let(ab,cd)=a.split_at_mut(n/2);let(a,b)=ab.split_at_mut(n/4);let(c,d)=cd.split_at_mut(n/4);
    fork(n>=PAR_NTT,||{fork(n>=PAR_NTT,||fntt4(a,t),||fntt4(b,t));},||{fork(n>=PAR_NTT,||fntt4(c,t),||fntt4(d,t));});
}
fn intt4(a:&mut[u64],t:&[u64]){
    let n=a.len();if n<=CACHE_LEAF {let t=&LEAF_TW[..];let odd=n.trailing_zeros()%2!=0;let mut k=if odd{8}else{4};if odd{for block in a.chunks_exact_mut(2){let(x,y)=block.split_at_mut(1);butterfly(x,y,t,t.len(),0,true);}}while k<=n{for block in a.chunks_exact_mut(k){quad_block(block,t,true);}k*=4;}return}
    {let(ab,cd)=a.split_at_mut(n/2);let(a,b)=ab.split_at_mut(n/4);let(c,d)=cd.split_at_mut(n/4);
    fork(n>=PAR_NTT,||{fork(n>=PAR_NTT,||intt4(a,t),||intt4(b,t));},||{fork(n>=PAR_NTT,||intt4(c,t),||intt4(d,t));});}
    quad_block(a,t,true);
}
fn fntt(a:&mut[u64],t:&[u64]){
    #[cfg(target_os="macos")]gpu::cpu_transform();
    if RADIX2.load(AO::Relaxed){fntt2(a,t)}else{fntt4(a,t)}
}
fn intt(a:&mut[u64],t:&[u64]){
    #[cfg(target_os="macos")]gpu::cpu_transform();
    if RADIX2.load(AO::Relaxed){intt2(a,t)}else{intt4(a,t)}
}
fn point_mul(x:&mut[u64],y:&[u64]){if x.len()>=PAR_NTT{let m=x.len()/2;let(a,b)=x.split_at_mut(m);let(c,d)=y.split_at(m);fork(true,||point_mul(a,c),||point_mul(b,d));}else{for(a,&b)in x.iter_mut().zip(y){*a=mmul(*a,b);}}}
fn point_square(x:&mut[u64]){if x.len()>=PAR_NTT{let m=x.len()/2;let(a,b)=x.split_at_mut(m);fork(true,||point_square(a),||point_square(b));}else{for a in x{*a=mmul(*a,*a);}}}
fn point_fused(x:&mut[u64],y:&[u64],z:&[u64],w:&[u64],same:bool){if x.len()>=PAR_NTT{let m=x.len()/2;let(a,b)=x.split_at_mut(m);let(c,d)=y.split_at(m);let(e,f)=z.split_at(m);let(g,h)=w.split_at(m);fork(true,||point_fused(a,c,e,g,same),||point_fused(b,d,f,h,same));}else{for i in 0..x.len(){let a=mmul(x[i],y[i]);let b=mmul(z[i],w[i]);x[i]=if same{madd(a,b)}else{msub(a,b)};}}}
fn coeffs(n:usize,d:u32)->usize{(9*n).div_ceil(d as usize)}
fn length(a:usize,b:usize,d:u32)->usize{(coeffs(a,d)+coeffs(b,d)-1).next_power_of_two()}
fn radix(d:u32)->u64{10u64.pow(d)}
fn bound(a:usize,b:usize,d:u32)->u128{coeffs(a.min(b),d)as u128*(radix(d)as u128-1).pow(2)}
fn choose(a:usize,b:usize)->u32{(3..=8).rev().find(|&d|bound(a,b,d)<P as u128).unwrap()}
// Stream between decimal bases without bigint division or a temporary digit vector.
const POW10:[u64;9]=[1,10,100,1000,10000,100000,1000000,10000000,100000000];
fn pack_fixed<const D:u32,const BASE:u64>(a:&Big,v:&mut[u64]){let mut z=0u64;let mut digits=0u32;let mut i=0;for &w in &a.0{z+=w as u64*POW10[digits as usize];digits+=9;while digits>=D{v[i]=z%BASE;z/=BASE;digits-=D;i+=1;}}if digits!=0{v[i]=z;}}
fn pack(a:&Big,v:&mut[u64],d:u32){match d{3=>pack_fixed::<3,1000>(a,v),4=>pack_fixed::<4,10000>(a,v),5=>pack_fixed::<5,100000>(a,v),6=>pack_fixed::<6,1000000>(a,v),7=>pack_fixed::<7,10000000>(a,v),8=>pack_fixed::<8,100000000>(a,v),_=>unreachable!()}}
enum Roots{Leaf,Owned(Vec<u64>),#[cfg(target_os="macos")]Shared(gpu::RootView)}
impl core::ops::Deref for Roots{type Target=[u64];fn deref(&self)->&[u64]{match self{Self::Leaf=>&LEAF_TW,Self::Owned(v)=>v,#[cfg(target_os="macos")]Self::Shared(v)=>v}}}
fn twiddles(l:usize)->Roots{
    assert!(l>=2&&l<=1usize<<32&&l.is_power_of_two());
    // A primitive CACHE_LEAF-th root also supplies every smaller power-of-two
    // transform by exact strides. These calls need neither allocation nor
    // root generation, including the radix-2 validation path.
    if l<=CACHE_LEAF{return Roots::Leaf}
    #[cfg(target_os="macos")]
    if let Some(v)=gpu::cached_roots(l){return Roots::Shared(v)}
    let mut t=vec![0;l/2];let w=mpow(7,(P-1)/l as u64);assert!(mpow(w,l as u64/2)==P-1);fill_twiddles(&mut t,w,1);Roots::Owned(t)
}
fn fill_twiddles(t:&mut[u64],w:u64,start:u64){if t.len()>=PAR_NTT{let m=t.len()/2;let right=mmul(start,mpow(w,m as u64));let(a,b)=t.split_at_mut(m);fork(true,||fill_twiddles(a,w,start),||fill_twiddles(b,w,right));}else{let mut z=start;for v in t{*v=z;z=mmul(z,w);}}}
fn spectrum(a:&Big,l:usize,d:u32,t:&[u64])->Vec<u64>{let mut x=vec![0;l];pack(a,&mut x,d);fntt(&mut x,t);x}
fn reconstruct(mut x:Vec<u64>,t:&[u64],d:u32,n:usize,signed:bool)->Big{
    intt(&mut x,t);let inv=mpow(x.len()as u64,P-2);
    unpack_digits(&x,inv,d,n,signed)
}
fn unpack_digits(x:&[u64],inv:u64,d:u32,n:usize,signed:bool)->Big{
    match d{3=>unpack::<3,1000>(&x,inv,n,signed),4=>unpack::<4,10000>(&x,inv,n,signed),5=>unpack::<5,100000>(&x,inv,n,signed),6=>unpack::<6,1000000>(&x,inv,n,signed),7=>unpack::<7,10000000>(&x,inv,n,signed),8=>unpack::<8,100000000>(&x,inv,n,signed),_=>unreachable!()}
}
fn unpack<const D:u32,const BASE:u64>(x:&[u64],inv:u64,n:usize,signed:bool)->Big{
    let mut carry=0i128;let mut z=0u64;let mut digits=0u32;let mut out=Vec::with_capacity(n+1);
    for i in 0..coeffs(n,D){let c=if i<x.len(){mmul(x[i],inv)}else{0};let c=if signed&&c>P/2{c as i128-P as i128}else{c as i128};let c=c+carry;let digit=c.rem_euclid(BASE as i128)as u64;carry=c.div_euclid(BASE as i128);z+=digit*POW10[digits as usize];digits+=D;while digits>=9{out.push((z%B)as u32);z/=B;digits-=9;}}
    assert_eq!(carry,0);if z!=0{out.push(z as u32)}let r=Big::new(out);assert!(r.n()<=n);r
}
fn ntt_mul(a:&Big,b:&Big)->Big{ntt_mul_digits(a,b,choose(a.n(),b.n()))}
fn ntt_mul_radix(a:&Big,b:&Big,wide:bool)->Big{ntt_mul_digits(a,b,if wide{6}else{3})}
fn ntt_mul_digits(a:&Big,b:&Big,d:u32)->Big{
    if a.is_zero()||b.is_zero(){return Big::zero()}assert!(bound(a.n(),b.n(),d)<P as u128);
    let full=length(a.n(),b.n(),d);
    #[cfg(target_os="macos")]
    if let Some(x)=gpu::multiply(a,b,d,full){return x}
    let na=coeffs(a.n(),d);let nb=coeffs(b.n(),d);let half=full/2;
    let wrap=(na+nb-1).saturating_sub(half);
    // In Z/PZ[X]/(X^half-1), coefficient i contains c_i+c_(i+half).
    // Recover the wrap high coefficients by convolving the reversed inputs.
    // Subtraction modulo P then recovers c_i exactly because each *linear*
    // coefficient is < P. The cyclic coefficient itself need not be < P.
    // This path saves half the main transform traffic, retaining a small
    // independent exact transform for the tail. No integer bits are discarded.
    if CYCLIC.load(AO::Relaxed) && half>=1024 && na<=half && nb<=half && wrap>0 && wrap<=half/32
        && (half!=PAR_NTT/2 || THREADS.load(AO::Relaxed)==1) {
        let t=twiddles(half);
        let square=core::ptr::eq(a,b);
        let mut av=vec![0;half];let mut bv=if square{Vec::new()}else{vec![0;half]};pack(a,&mut av,d);if !square{pack(b,&mut bv,d);}
        let tail_len=(2*wrap-1).next_power_of_two().max(2);
        let mut ar=vec![0;tail_len];let mut br=vec![0;tail_len];
        for i in 0..wrap{ar[i]=av[na-1-i];if !square{br[i]=bv[nb-1-i];}}
        let tt=twiddles(tail_len);fntt(&mut ar,&tt);if square{point_square(&mut ar)}else{fntt(&mut br,&tt);point_mul(&mut ar,&br);}intt(&mut ar,&tt);
        let ti=mpow(tail_len as u64,P-2);
        if square{fntt(&mut av,&t);point_square(&mut av)}else{fork(half>=PAR_NTT,||fntt(&mut av,&t),||fntt(&mut bv,&t));point_mul(&mut av,&bv);}drop(bv);intt(&mut av,&t);
        let inv=mpow(half as u64,P-2);
        // Keep normalized residues so unpack can use an identity scale.
        for x in &mut av{*x=mmul(*x,inv);}
        av.resize(na+nb-1,0);
        for i in 0..wrap{let high=mmul(ar[wrap-1-i],ti);av[i]=msub(av[i],high);av[half+i]=high;}
        return unpack_digits(&av,1,d,a.n()+b.n(),false)
    }
    let l=full;let t=twiddles(l);
    let mut x=if core::ptr::eq(a,b){let mut x=spectrum(a,l,d,&t);point_square(&mut x);x}else{let(mut x,y)=fork(l>=PAR_NTT,||spectrum(a,l,d,&t),||spectrum(b,l,d,&t));point_mul(&mut x,&y);x};
    reconstruct(core::mem::take(&mut x),&t,d,a.n()+b.n(),false)
}

#[derive(Clone)] struct Signed{v:Big,neg:bool}
impl Signed{
    fn add(self,b:Self)->Self{if self.neg==b.neg{Self{v:self.v.add(&b.v),neg:self.neg}}else{match self.v.cmp(&b.v){Ordering::Greater=>Self{v:self.v.sub(&b.v),neg:self.neg},Ordering::Less=>Self{v:b.v.sub(&self.v),neg:b.neg},Ordering::Equal=>Self{v:Big::zero(),neg:false}}}}
    fn mul(&self,b:&Big)->Self{Self{v:self.v.mul(b),neg:self.neg}}
}
struct Triple{p:Big,q:Big,t:Signed}
fn gcd(mut a:u64,mut b:u64)->u64{while b!=0{let r=a%b;a=b;b=r;}a}
fn leaf(k:u64)->Triple{
    if k==0{return Triple{p:Big::one(),q:Big::one(),t:Signed{v:Big::from(A as u128),neg:false}}}
    let mut p=[6*k-5,2*k-1,6*k-1];let mut q=[C,k,k,k];
    for a in &mut p{for b in &mut q{let g=gcd(*a,*b);*a/=g;*b/=g;}}
    let p=Big::from(p.into_iter().map(u128::from).product());let q=if let Some(q)=q.iter().try_fold(1u128,|a,&b|a.checked_mul(b as u128)){Big::from(q)}else{q.into_iter().fold(Big::one(),|a,b|a.mul_small(b))};
    let t=Signed{v:p.mul_small(A+LIN*k),neg:k&1!=0};Triple{p,q,t}
}
fn merge_small(mut a:Triple,mut b:Triple)->Triple{
    // Exact cross-cancellation for short operands only; global factor sieve is future work.
    if a.p.n()<=4 && b.q.n()<=4 {
        let(mut x,mut y)=(a.p.as_u128(),b.q.as_u128());while y!=0{let r=x%y;x=y;y=r;}
        if x>1 {a.p=Big::from(a.p.as_u128()/x);b.q=Big::from(b.q.as_u128()/x);}
    }
    let t=a.t.mul(&b.q).add(b.t.mul(&a.p));let p=a.p.mul(&b.p);let q=a.q.mul(&b.q);Triple{p,q,t}
}
// Prime-factor sidecars encode EXACT P and Q, independently of T. Odd SPF
// table uses u16 because sqrt(6*N) < 65536 for the supported digit range.
// For raw leaves k>=1:
//   v_p(P[a,b)) = sum_k [v_p(6k-5)+v_p(2k-1)+v_p(6k-1)],
//   v_p(Q[a,b)) = (b-a)*v_p(C) + 3*sum_{j>=1}
//                 (floor((b-1)/p^j)-floor((a-1)/p^j)).
// For p coprime to 6, each numerator progression contributes the count
// of its unique root residue modulo p^j. The SPF implementation evaluates
// these same valuations directly, then subtracts each known cancellation.
// At a merge g=prod p^min(v_p(P_L),v_p(Q_R)) divides *all* three raw
// outputs: P_L*P_R, Q_L*Q_R, T_L*Q_R+P_L*T_R. Cancelling g therefore
// preserves both P/Q and T/Q. No assumption about factors of T is needed.
type Factors=Vec<(u32,u64)>;
struct Sieve(Vec<u16>);
impl Sieve{
    fn new(limit:usize)->Self{let mut v=vec![0u16;limit/2+1];let mut p=3usize;while p<=limit/p{if v[p/2]==0{let mut j=p*p;while j<=limit{if v[j/2]==0{v[j/2]=p as u16;}j+=2*p;}}p+=2;}Self(v)}
    fn factor(&self,mut x:u64,scale:u64,out:&mut Factors){if x==0{return}if x%2==0{let e=x.trailing_zeros();out.push((2,e as u64*scale));x>>=e;}while x>1{let p=self.0[x as usize/2]as u64;let p=if p==0{x}else{p};let mut e=0;while x%p==0{x/=p;e+=scale;}out.push((p as u32,e));}}
}
fn canonical(mut f:Factors)->Factors{f.sort_unstable_by_key(|x|x.0);let mut r:Factors=Vec::with_capacity(f.len());for(p,e)in f{if let Some(last)=r.last_mut(){if last.0==p{last.1+=e;continue}}r.push((p,e));}r}
fn combine(a:&Factors,b:&Factors,cancel:bool)->(Factors,Factors,Factors){let(mut i,mut j)=(0,0);let(mut x,mut y,mut g)=(Vec::new(),Vec::new(),Vec::new());while i<a.len()||j<b.len(){if j==b.len()||(i<a.len()&&a[i].0<b[j].0){x.push(a[i]);i+=1;}else if i==a.len()||b[j].0<a[i].0{if cancel{y.push(b[j]);}else{x.push(b[j]);}j+=1;}else{let(p,e)=a[i];let f=b[j].1;if cancel{let m=e.min(f);g.push((p,m));if e>m{x.push((p,e-m));}if f>m{y.push((p,f-m));}}else{x.push((p,e+f));}i+=1;j+=1;}}(x,y,g)}
fn product(f:&[(u32,u64)])->Big{
    // Pair known 2- and 5-valuations before materializing any integers.
    // 2^e*5^e=10^e is a radix shift plus at most one small multiply.
    // Recursive subproducts use product_inner so the pairing is done once.
    if let (Some(&(2,a)),Some(i))=(f.first(),f.iter().take(3).position(|&(p,_)|p==5)){
        let e=a.min(f[i].1);if e>0{
            let mut rest=f.to_vec();rest[0].1-=e;rest[i].1-=e;rest.retain(|&(_,v)|v!=0);
            let e=usize::try_from(e).unwrap();return product_inner(&rest).mul_small(10u64.pow((e%9)as u32)).shl(e/9)
        }
    }
    product_inner(f)
}
fn product_inner(f:&[(u32,u64)])->Big{
    if f.is_empty(){return Big::one()}
    if f.len()==1{let(p,mut e)=f[0];let mut x=Big::from(p as u128);let mut r=Big::one();while e!=0{if e&1!=0{r=r.mul(&x);}e>>=1;if e!=0{x=x.square();}}return r}
    // Pack small factors into u64 words before constructing big products.
    let weight=|f:&[(u32,u64)]|f.iter().map(|&(p,e)|(32-p.leading_zeros())as u64*e).sum::<u64>();
    if weight(f)<=60{let mut r=1u64;for &(p,e) in f{for _ in 0..e{r*=p as u64;}}return Big::from(r as u128)}
    let total=weight(f);let mut acc=0;let mut m=1;for(i,&(p,e))in f.iter().enumerate().take(f.len()-1){acc+=(32-p.leading_zeros())as u64*e;m=i+1;if acc>=total/2{break}}
    let(a,b)=fork(total>1<<20,||product_inner(&f[..m]),||product_inner(&f[m..]));a.mul(&b)
}
fn divide_exact(a:&Big,g:&Big)->Big{if g.n()==1{let(q,r)=a.div_small(g.0[0]as u64);assert_eq!(r,0);q}else{let(q,r)=a.div_rem(g);assert!(r.is_zero());q}}
struct FactTriple{v:Triple,p:Factors,q:Factors}
fn fact_leaf(k:u64,s:&Sieve)->FactTriple{let v=leaf(k);if k==0{return FactTriple{v,p:Vec::new(),q:Vec::new()}}let mut p=Vec::new();for a in [6*k-5,2*k-1,6*k-1]{s.factor(a,1,&mut p);}let mut q=vec![(2,15),(3,2),(5,3),(23,3),(29,3)];s.factor(k,3,&mut q);let(p,q,_)=combine(&canonical(p),&canonical(q),true);FactTriple{v,p,q}}
// Fuse the two T products in one inverse transform. Reuse P_L and Q_R
// spectra for the P and Q products when the same transform length is useful.
fn merged_values(a:Triple,b:Triple)->Triple{
    merged_values_inner(a,b,true)
}
fn merged_values_inner(a:Triple,b:Triple,materialize:bool)->Triple{
    let maxn=a.t.v.n().max(b.t.v.n()).max(a.p.n()).max(b.q.n());
    if maxn<NTT_CUT || a.t.v.is_zero()||b.t.v.is_zero(){let t=a.t.mul(&b.q).add(b.t.mul(&a.p));return Triple{p:if materialize{a.p.mul(&b.p)}else{Big::zero()},q:if materialize{a.q.mul(&b.q)}else{Big::zero()},t}}
    let d=(3..=8).rev().find(|&d|2*(bound(a.t.v.n(),b.q.n(),d)+bound(a.p.n(),b.t.v.n(),d))<P as u128).unwrap();
    let l1=length(a.t.v.n(),b.q.n(),d);let l2=length(a.p.n(),b.t.v.n(),d);let l=l1.max(l2);
    #[cfg(target_os="macos")]
    if !materialize&&l1==l2{
        let tn=(a.t.v.n()+b.q.n()).max(a.p.n()+b.t.v.n())+1;
        if let Some(v)=gpu::fused(&a.t.v,&b.q,&a.p,&b.t.v,d,l,a.t.neg==b.t.neg,tn){
            return Triple{p:Big::zero(),q:Big::zero(),t:Signed{v,neg:a.t.neg}}
        }
    }
    if l1!=l2 {let(t1,t2)=fork(l>=PAR_NTT,||a.t.mul(&b.q),||b.t.mul(&a.p));return Triple{p:if materialize{a.p.mul(&b.p)}else{Big::zero()},q:if materialize{a.q.mul(&b.q)}else{Big::zero()},t:t1.add(t2)}}
    let tw=twiddles(l);let (pl,qr)=fork(l>=PAR_NTT,||spectrum(&a.p,l,d,&tw),||spectrum(&b.q,l,d,&tw));
    let(mut tl,tr)=fork(l>=PAR_NTT,||spectrum(&a.t.v,l,d,&tw),||spectrum(&b.t.v,l,d,&tw));
    let same=a.t.neg==b.t.neg;
    // Alternating Chudnovsky terms have strictly decreasing magnitudes;
    // their ratio is <= (72/C)*(1+LIN/A) < 1 for every k>=0.
    // Thus any nonempty interval sum has the sign of its first term.
    let tn=(a.t.v.n()+b.q.n()).max(a.p.n()+b.t.v.n())+1;
    if !materialize{
        let neg=a.t.neg;drop(a);drop(b);
        point_fused(&mut tl,&qr,&pl,&tr,same);
        // All read-only spectra are dead. Release them before the inverse
        // traverses tl; no full-size input remains live for local stages.
        drop(tr);drop(pl);drop(qr);intt(&mut tl,&tw);drop(tw);
        let inv=mpow(l as u64,P-2);
        let t=Signed{v:unpack_digits(&tl,inv,d,tn,true),neg};
        return Triple{p:Big::zero(),q:Big::zero(),t}
    }
    point_fused(&mut tl,&qr,&pl,&tr,same);drop(tr);
    let t=Signed{v:reconstruct(tl,&tw,d,tn,true),neg:a.t.neg};
    let p=if length(a.p.n(),b.p.n(),d)==l&&bound(a.p.n(),b.p.n(),d)<P as u128{let mut x=spectrum(&b.p,l,d,&tw);point_mul(&mut x,&pl);reconstruct(x,&tw,d,a.p.n()+b.p.n(),false)}else{a.p.mul(&b.p)};drop(pl);
    let q=if length(a.q.n(),b.q.n(),d)==l&&bound(a.q.n(),b.q.n(),d)<P as u128{let mut x=spectrum(&a.q,l,d,&tw);point_mul(&mut x,&qr);reconstruct(x,&tw,d,a.q.n()+b.q.n(),false)}else{a.q.mul(&b.q)};
    Triple{p,q,t}
}
fn fact_merge(mut a:FactTriple,mut b:FactTriple)->FactTriple{
    let (pl,qr,g)=combine(&a.p,&b.q,true);
    if !g.is_empty(){
        // Rebuild the shorter side or divide by the cancelled product.
        let g=product(&g);let(x,y)=fork(g.n()>NTT_CUT,||if g.n()>a.v.p.n()/2{product(&pl)}else{divide_exact(&a.v.p,&g)},||if g.n()>b.v.q.n()/2{product(&qr)}else{divide_exact(&b.v.q,&g)});a.v.p=x;b.v.q=y;
    }
    let p=combine(&pl,&b.p,false).0;let q=combine(&a.q,&qr,false).0;
    FactTriple{v:merged_values(a.v,b.v),p,q}
}
fn split_fact(a:u64,b:u64,s:&Sieve)->FactTriple{if b-a==1{return fact_leaf(a,s)}let m=a+(b-a)/2;let(x,y)=fork(b-a>=2048,||split_fact(a,m,s),||split_fact(m,b,s));fact_merge(x,y)}
// An alternative exact graph: retain P and Q as prime valuations above a
// small leaf block. Only materialize P_L/g and Q_R/g when needed for T.
// This eliminates all large cancellation divisions and the P and Q products
// at these nodes, at the cost of rebuilding reduced factors. The original
// graph remains selectable for reproducible comparisons.
struct FactSum{t:Signed,p:Factors,q:Factors}
fn split_sum(a:u64,b:u64,s:&Sieve)->FactSum{
    if b-a<=128{let x=split_fact(a,b,s);return FactSum{t:x.v.t,p:x.p,q:x.q}}
    let m=a+(b-a)/2;
    let(x,y)=fork(b-a>=2048,||split_sum(a,m,s),||split_sum(m,b,s));
    let(pl,qr,_)=combine(&x.p,&y.q,true);
    // Finish the factor graph first. Its inputs are dead before allocating
    // integer products or spectra, rather than surviving through the NTT.
    drop(x.p);drop(y.q);
    let pf=combine(&pl,&y.p,false).0;drop(y.p);
    let qf=combine(&x.q,&qr,false).0;drop(x.q);
    let(p,q)=fork(b-a>=2048,||product(&pl),||product(&qr));
    drop(pl);drop(qr);
    let v=merged_values_inner(Triple{p,q:Big::zero(),t:x.t},Triple{p:Big::zero(),q,t:y.t},false);
    FactSum{t:v.t,p:pf,q:qf}
}
fn split_selected(a:u64,b:u64,s:&Sieve)->Triple{
    if !FACTORED.load(AO::Relaxed){return split_fact(a,b,s).v}
    let x=split_sum(a,b,s);let(p,q)=fork(b-a>=2048,||product(&x.p),||product(&x.q));Triple{p,q,t:x.t}
}
fn split_reference(a:u64,b:u64)->Triple{if b-a==1{return leaf(a)}let m=a+(b-a)/2;merge_small(split_reference(a,m),split_reference(m,b))}
fn terms(d:usize)->u64{((d as u64+GUARD as u64)*10_000/141_816)+3}
fn sum_only(d:usize){
    let n=terms(d);let start=now();let sieve=Sieve::new((6*n)as usize);let tf=now();
    // Return an exact rational representation, T / product(Q factors).
    // P factors are retained for the adjacent-term tail endpoint. No root
    // P or Q bigint is needed to evaluate this representation of the sum.
    let x=split_sum(0,n,&sieve);drop(sieve);let end=now();
    assert!(!x.t.neg&&!x.t.v.is_zero());
    unsafe{printf(c"series_only requested_decimal_digits=%llu terms=%llu threads=%llu T_limbs=%llu P_factors=%llu Q_factors=%llu sieve=%.6f s split=%.6f s total=%.6f s\n".as_ptr(),d as u64,n,THREADS.load(AO::Relaxed)as u64,x.t.v.n()as u64,x.p.len()as u64,x.q.len()as u64,tf-start,end-tf,end-start);fflush(ptr::null_mut());}
    core::hint::black_box(x);
}
// Compute the k-th power of 4001+40*sqrt(10005), using binary powering.
// Doubling uses one square and one product; an odd step uses only small
// multipliers. Unlike pure doubling this selects precision without a 2x
// overshoot. Every step preserves p^2-10005*q^2=1 exactly.
fn pell_pair(k:usize)->(Big,Big){
    assert!(k>0);let(mut p,mut q)=(Big::from(4001),Big::from(40));
    for bit in (0..usize::BITS-1-k.leading_zeros()).rev(){
        let(pp,pq)=fork(p.n()>=NTT_CUT,||p.square(),||p.mul(&q));
        p=pp.mul_small(2).sub(&Big::one());q=pq.mul_small(2);
        if (k>>bit)&1!=0{
            let np=p.mul_small(4001).add(&q.mul_small(400200));
            q=p.mul_small(40).add(&q.mul_small(4001));p=np;
        }
    }(p,q)
}
fn pell_root(s:usize)->Big{
    // For k>=1, p_k>=4001*8001^(k-1), q_k>=40*8001^(k-1).
    // Both ratios follow from the positive Pell recurrence and q/p>=40/4001.
    // Since 8001^10>10^39 and 160040>10^3.8, p_k*q_k>10^(7.8*k-4).
    // The integer schedule below guarantees p*q>10^s, without floating logs.
    let k=(5*s+20).div_ceil(39);let(p,q)=pell_pair(k);
    let upper=p.mul(&Big::pow10(s)).div_rem(&q).0;
    // Upper/lower Pell endpoints differ by 1/(p*q); after decimal scaling
    // their distance is <1. Thus floor(upper) is the true floor or one high.
    let target=Big::pow10(2*s).mul_small(10005);let sq=upper.square();
    if sq.cmp(&target)==Ordering::Greater{upper.sub(&Big::one())}else{upper}
}
// Certify both alternating-series endpoints using a single exact division.
fn pi(d:usize)->Option<Vec<u8>>{
    let n=terms(d);
    let start=now();let sieve=Sieve::new((6*n)as usize);let tf=now();let x=split_selected(0,n,&sieve);drop(sieve);let ts=now();
    assert!(!x.t.neg&&!x.t.v.is_zero());
    let root=if PELL.load(AO::Relaxed){pell_root(d+GUARD)}else{Big::pow10(2*(d+GUARD)).mul_small(10005).sqrt()};let tr=now();
    let delta=x.q.mul_small(K);
    let den=x.t.v.shl(GUARD/9).mul_small(10u64.pow((GUARD%9)as u32));
    let (first,rem)=root.mul(&delta).div_rem(&den);let tq=now();
    let cap=Big::from(4*10u128.pow((d%9)as u32)).shl(d/9);
    if first.cmp(&cap)!=Ordering::Less{return None}
    // For adjacent partial sum, denominator is den*v +/- e, before cancellation.
    let leaf=leaf(n);
    let e=x.p.mul(&leaf.t.v).mul_small(10u64.pow((GUARD%9)as u32)).shl(GUARD/9);
    // (first+1)*e <= 4*10^d*e; multiplication by the radix power is just a shift.
    let margin=e.mul_small(4*10u64.pow((d%9)as u32)).shl(d/9);
    let gap=den.sub(&rem);
    if gap.cmp(&delta)!=Ordering::Greater{return None}
    if n&1==0 {
        // Next partial sum is larger; its lower pi bound must not cross first.
        if rem.mul(&leaf.q).cmp(&margin)==Ordering::Less{return None}
    }else{
        // Next partial sum is smaller; its upper pi bound must stay below first+1.
        if gap.sub(&delta).mul(&leaf.q).cmp(&margin)!=Ordering::Greater{return None}
    }
    let tc=now();let mut text=first.text();assert!(text.len()==d+1&&text[0]==b'3');text.insert(1,b'.');let td=now();
    unsafe{printf(c"digits=%llu terms=%llu threads=%llu factored=%u pell=%u cyclic=%u sieve=%.6f s split=%.6f s sqrt=%.6f s quotient=%.6f s checks=%.6f s decimal=%.6f s total=%.6f s\n".as_ptr(),d as u64,n,THREADS.load(AO::Relaxed)as u64,FACTORED.load(AO::Relaxed)as u32,PELL.load(AO::Relaxed)as u32,CYCLIC.load(AO::Relaxed)as u32,tf-start,ts-tf,tr-ts,tq-tr,tc-tq,td-tc,td-start);fflush(ptr::null_mut());}
    Some(text)
}

fn rng(s:&mut u64)->u64{*s=s.wrapping_mul(6364136223846793005).wrapping_add(1);*s}
fn rand_big(n:usize,s:&mut u64)->Big{let mut a=Vec::with_capacity(n);for _ in 0..n{a.push((rng(s)%B)as u32)}*a.last_mut().unwrap()|=1;Big::new(a)}
fn selftest(){let mut seed=42;
    #[cfg(all(target_arch="aarch64",target_os="macos"))]
    if SME_ENABLED.load(AO::Relaxed){for (n,m) in [(100,100),(101,111),(112,112)]{
        let a=Big(vec![(B-1)as u32;n]);let b=Big(vec![(B-1)as u32;m]);assert_eq!(a.mul(&b),school(&a,&b));
        let a=rand_big(n,&mut seed);let b=rand_big(m,&mut seed);assert_eq!(a.mul(&b),school(&a,&b));
    }}
    for a in [0,1,EPS,P/2,P-2,P-1]{for b in [0,1,EPS,P/2,P-2,P-1]{assert_eq!(mmul(a,b),(a as u128*b as u128%P as u128)as u64);}}
    for _ in 0..10000{let a=rng(&mut seed)%P;let b=rng(&mut seed)%P;assert_eq!(mmul(a,b),(a as u128*b as u128%P as u128)as u64);}
    for d in 3..=8{for half in [1024,4096]{let n=half*d as usize/18+1;let a=rand_big(n,&mut seed);let b=rand_big(n+1,&mut seed);if bound(a.n(),b.n(),d)<P as u128{assert_eq!(ntt_mul_digits(&a,&b,d),school(&a,&b));}}}
    for z in [1,17,257]{let a=rand_big(31,&mut seed).shl(z);let b=rand_big(29,&mut seed).shl(z/2);assert_eq!(a.mul(&b),school(&a,&b));assert_eq!(a.square(),school(&a,&a));}
    for e in [1,8,9,10,100,1000]{let f=vec![(2,e+7),(3,11),(5,e)];assert_eq!(product(&f),product_inner(&f));}
    for k in 1..=25{let(p,q)=pell_pair(k);assert_eq!(p.square(),q.square().mul_small(10005).add(&Big::one()));}
    for s in [1,2,3,7,15,31,63,127,255,1024,4096]{assert_eq!(pell_root(s),Big::pow10(2*s).mul_small(10005).sqrt());}
    // Boundary cases exercise cyclic recovery (including squares and unequal
    // widths) against a separately normalized schoolbook implementation.
    for &(n,m) in &[(171,171),(172,170),(342,343),(683,684),(1366,1367)]{
        for heavy in [false,true]{
            let a=if heavy{Big(vec![(B-1)as u32;n])}else{rand_big(n,&mut seed)};
            let b=if heavy{Big(vec![(B-1)as u32;m])}else{rand_big(m,&mut seed)};
            let r=school(&a,&b);assert_eq!(comba(&a,&b),r);
            assert_eq!(ntt_mul_digits(&a,&b,3),r);
            assert_eq!(ntt_mul_digits(&a,&a,3),school(&a,&a));
        }
    }
    for e in 1..=12{let n=1usize<<e;let t=twiddles(n);let a:Vec<u64>=(0..n).map(|_|rng(&mut seed)%P).collect();let(mut x,mut y)=(a.clone(),a.clone());fntt2(&mut x,&t);fntt4(&mut y,&t);assert_eq!(x,y);intt4(&mut y,&t);for(i,&z)in a.iter().enumerate(){assert_eq!(y[i],mmul(z,n as u64));}}
    let sieve=Sieve::new(18000);
    for (a,b) in [(0,1),(0,32),(1,50),(50,81),(1,1000),(0,3000)]{let x=split_fact(a,b,&sieve);let z=split_sum(a,b,&sieve);assert_eq!(z.t.v,x.v.t.v);assert_eq!(z.t.neg,x.v.t.neg);assert_eq!(z.p,x.p);assert_eq!(z.q,x.q);let y=split_reference(a,b);assert_eq!(x.v.p,product(&x.p));assert_eq!(x.v.q,product(&x.q));assert_eq!(x.v.p.mul(&y.q),y.p.mul(&x.v.q));assert_eq!(x.v.t.neg,y.t.neg);assert_eq!(x.v.t.v.mul(&y.q),y.t.v.mul(&x.v.q));}
    
    for &neg in &[false,true]{let a=Triple{p:rand_big(260,&mut seed),q:rand_big(260,&mut seed),t:Signed{v:rand_big(261,&mut seed),neg:false}};let b=Triple{p:rand_big(260,&mut seed),q:rand_big(260,&mut seed),t:Signed{v:rand_big(259,&mut seed),neg}};let expected=a.t.mul(&b.q).add(b.t.mul(&a.p));let p=a.p.mul(&b.p);let q=a.q.mul(&b.q);let actual=merged_values(a,b);assert_eq!(actual.t.neg,expected.neg);assert_eq!(actual.t.v,expected.v);assert_eq!(actual.p,p);assert_eq!(actual.q,q);}
    for &(n,m)in &[(1024,80),(1,1),(2,2),(8,3),(25,25),(64,31),(256,25),(256,256),(513,129)]{let a=rand_big(n,&mut seed);let b=rand_big(m,&mut seed);let r=school(&a,&b);assert!(a.square()==school(&a,&a));assert!(a.mul(&b)==r);assert!(ntt_mul_radix(&a,&b,true)==r);assert!(ntt_mul_radix(&a,&b,false)==r);for d in 3..=8{if bound(a.n(),b.n(),d)<P as u128{assert_eq!(ntt_mul_digits(&a,&b,d),r);}}assert!(r.div_rem(&a)==(b.clone(),Big::zero()));let c=r.add(&Big::one());if a.cmp(&Big::one())==Ordering::Greater{assert!(c.div_rem(&a)==(b,Big::one()));}}
    for _ in 0..200 {let n=(rng(&mut seed)%40+2)as usize;let m=(rng(&mut seed)%40+2)as usize;let a=rand_big(n,&mut seed);let b=rand_big(m,&mut seed);let(q,r)=a.div_rem(&b);assert!(q.mul(&b).add(&r)==a&&r.cmp(&b)==Ordering::Less);let (x,sr)=a.sqrt_rem();assert!(x.square().add(&sr)==a);assert!(sr.cmp(&x.mul_small(2).add(&Big::one()))==Ordering::Less);assert!(x.mul(&x).cmp(&a)!=Ordering::Greater);let y=x.add(&Big::one());assert!(y.mul(&y).cmp(&a)==Ordering::Greater);}
    // Exercise threaded transforms on a carry-heavy product with an exact closed form.
    if THREADS.load(AO::Relaxed)>1{let n=32768;let a=Big(vec![(B-1)as u32;n]);let z=a.square();let mut expected=vec![0u32;2*n];expected[0]=1;expected[n]=(B-2)as u32;expected[n+1..].fill((B-1)as u32);assert_eq!(z,Big(expected));}
    let text=pi(100).unwrap();assert!(text.as_slice()==b"3.1415926535897932384626433832795028841971693993751058209749445923078164062862089986280348253421170679");say(c"selftest passed");
}
fn kernel_bench(){
    let mut seed=71;
    for &(n,m) in &[(1,1),(4,4),(8,8),(16,16),(24,24),(48,24),(256,24)]{
        let a=rand_big(n,&mut seed);let b=rand_big(m,&mut seed);assert_eq!(school(&a,&b),comba(&a,&b));
        let reps=1000000/(n*m).max(1);let start=now();
        for _ in 0..reps{core::hint::black_box(school(core::hint::black_box(&a),&b));}let mid=now();
        for _ in 0..reps{core::hint::black_box(comba(core::hint::black_box(&a),&b));}let end=now();
        unsafe{printf(c"kernel n=%llu m=%llu reps=%llu school=%.9f s comba=%.9f s\n".as_ptr(),n as u64,m as u64,reps as u64,(mid-start)/reps as f64,(end-mid)/reps as f64);}
    }
    for n in [1366,5462,21846,87382]{
        let a=rand_big(n,&mut seed);let b=rand_big(n,&mut seed);
        let start=now();CYCLIC.store(false,AO::Relaxed);let x=ntt_mul_digits(&a,&b,6);let mid=now();
        CYCLIC.store(true,AO::Relaxed);let y=ntt_mul_digits(&a,&b,6);let end=now();assert_eq!(x,y);
        unsafe{printf(c"ntt_boundary limbs=%llu linear=%.6f s tail_policy=%.6f s\n".as_ptr(),n as u64,mid-start,end-mid);}
    }
}
fn copy_bandwidth(a:&[u64],b:&mut[u64],workers:usize){
    if workers>1{let m=a.len()/2;let(x,y)=a.split_at(m);let(u,v)=b.split_at_mut(m);fork(true,||copy_bandwidth(x,u,workers/2),||copy_bandwidth(y,v,workers-workers/2));}
    else{for _ in 0..16{core::hint::black_box(&mut *b).copy_from_slice(core::hint::black_box(a));}}
}
fn bandwidth_bench(){
    let a=vec![0x123456789abcdef0u64;1<<25];let mut b=vec![0u64;a.len()];
    // Initial page population and a warmup precede the timer. These arrays
    // exceed the queried M4 Pro cache capacities. Report useful read+write
    // bytes, not an inferred physical DRAM transaction count.
    b.copy_from_slice(&a);let start=now();copy_bandwidth(&a,&mut b,THREADS.load(AO::Relaxed));let elapsed=now()-start;
    assert_eq!(a,b);unsafe{printf(c"copy threads=%llu working_set_MiB=512 useful_read_write_GB=8.589935 elapsed=%.6f s useful_GB_per_s=%.3f\n".as_ptr(),THREADS.load(AO::Relaxed)as u64,elapsed,8589934592.0/elapsed/1e9);}
}
// Four exact 16x16 unsigned-byte dot-product tiles on the M4 SME unit.
// Private ZA; called only from non-streaming Rust with no live ZA state.
// SMSTART/SMSTOP clear vector state, so preserve ABI-required d8..d15.
// Each K/4 step loads 64 A bytes once and 256 B bytes for four ZA tiles.
// Output is 1024 u32 elements; the same A vector feeds four UMOPA instructions.
// Caller bounds K*255^2 < 2^32. No floating point or modular recovery.
#[cfg(all(target_arch="aarch64",target_os="macos"))]
core::arch::global_asm!(r#"
.text
.arch armv9-a+sme
.p2align 4
_gigapi_sme_tile:
    sub sp, sp, #64
    stp d8, d9, [sp]
    stp d10, d11, [sp, #16]
    stp d12, d13, [sp, #32]
    stp d14, d15, [sp, #48]
    smstart
    rdsvl x8, #1
    cmp x8, #64
    b.ne 5f
    ptrue p0.b
1:  zero {za}
    mov x9, x0
    mov x10, x1
    mov x11, x3
2:  ld1b {z0.b}, p0/z, [x9]
    ld1b {z1.b}, p0/z, [x10]
    ld1b {z2.b}, p0/z, [x10, #1, mul vl]
    ld1b {z3.b}, p0/z, [x10, #2, mul vl]
    ld1b {z4.b}, p0/z, [x10, #3, mul vl]
    umopa za0.s, p0/m, p0/m, z0.b, z1.b
    umopa za1.s, p0/m, p0/m, z0.b, z2.b
    umopa za2.s, p0/m, p0/m, z0.b, z3.b
    umopa za3.s, p0/m, p0/m, z0.b, z4.b
    add x9, x9, #64
    add x10, x10, #256
    subs x11, x11, #1
    b.ne 2b
    subs x4, x4, #1
    b.ne 1b
    mov w12, #0
    mov x11, x2
3:  mova z0.s, p0/m, za0h.s[w12, 0]
    st1w {z0.s}, p0, [x11]
    add x9, x11, #1024
    mova z1.s, p0/m, za1h.s[w12, 0]
    st1w {z1.s}, p0, [x9]
    add x9, x9, #1024
    mova z2.s, p0/m, za2h.s[w12, 0]
    st1w {z2.s}, p0, [x9]
    add x9, x9, #1024
    mova z3.s, p0/m, za3h.s[w12, 0]
    st1w {z3.s}, p0, [x9]
    add x11, x11, #64
    add w12, w12, #1
    cmp w12, #16
    b.ne 3b
5:  smstop
    mov x0, x8
    ldp d8, d9, [sp]
    ldp d10, d11, [sp, #16]
    ldp d12, d13, [sp, #32]
    ldp d14, d15, [sp, #48]
    add sp, sp, #64
    ret
"#,options(raw));
#[cfg(all(target_arch="aarch64",target_os="macos"))]
unsafe extern "C"{fn gigapi_sme_tile(a:*const u8,b:*const u8,c:*mut u32,blocks:usize,reps:usize)->usize;}
#[cfg(all(target_arch="aarch64",target_os="macos"))]
fn sme_pack(a:&[u8;512],b:&[u8;512],ap:&mut[u8],bp:&mut[u8]){
    assert!(ap.len()>=132*64&&bp.len()>=132*256);
    unsafe{sme_pack_raw(a,b,ap.as_mut_ptr(),bp.as_mut_ptr());}
}
#[cfg(all(target_arch="aarch64",target_os="macos"))]
unsafe fn sme_pack_raw(a:&[u8;512],b:&[u8;512],ap:*mut u8,bp:*mut u8){
    // Caller supplies distinct writable 8,448/33,792-byte panels. The loops
    // cover every output byte exactly once; no output is read before written.
    let mut pa=[0u8;544];let mut pb=[0u8;1536];pa[16..528].copy_from_slice(a);pb[512..1024].copy_from_slice(b);
    for k in 0..132{for r in 0..16{
        unsafe{ptr::copy_nonoverlapping(pa.as_ptr().add(4*k+r+1),ap.add(k*64+4*r),4);}
        for tile in 0..4{let j=512+16*(r+16*tile)+12-4*k;
            let v=u32::from_le_bytes(pb[j..j+4].try_into().unwrap()).swap_bytes();
            unsafe{ptr::copy_nonoverlapping(v.to_le_bytes().as_ptr(),bp.add(k*256+64*tile+4*r),4);}}
    }}
}
#[cfg(all(target_arch="aarch64",target_os="macos"))]
fn sme_digits(a:&Big,out:&mut[u8;512]){
    let(mut z,mut digits,mut i)=(0u64,0u32,0usize);
    for &x in &a.0{z+=x as u64*POW10[digits as usize];digits+=9;
        while digits>=2{out[i]=(z%100)as u8;z/=100;digits-=2;i+=1;}}
    if digits!=0{out[i]=z as u8;}
}
#[cfg(all(target_arch="aarch64",target_os="macos"))]
fn sme_mul(a:&Big,b:&Big)->Big{
    // Decimal radix 100 avoids binary/decimal conversion. The coefficient
    // bound is 512*99^2=5,018,112 < 2^32; normalization is exact.
    let(mut ad,mut bd)=([0u8;512],[0u8;512]);sme_digits(a,&mut ad);sme_digits(b,&mut bd);
    let mut ap=core::mem::MaybeUninit::<[u8;132*64]>::uninit();
    let mut bp=core::mem::MaybeUninit::<[u8;132*256]>::uninit();
    let mut c=core::mem::MaybeUninit::<[u32;1024]>::uninit();
    // Panels are fully written by sme_pack_raw; the matrix kernel writes all
    // 1,024 output coefficients. Skip 46,336 bytes of redundant zero initialization.
    unsafe{sme_pack_raw(&ad,&bd,ap.as_mut_ptr().cast(),bp.as_mut_ptr().cast());}
    assert_eq!(unsafe{gigapi_sme_tile(ap.as_ptr().cast(),bp.as_ptr().cast(),c.as_mut_ptr().cast(),132,1)},64);
    let c=unsafe{c.assume_init_ref()};
    let(mut carry,mut z,mut digits)=(0u64,0u64,0u32);let mut out=Vec::with_capacity(a.n()+b.n()+1);
    for i in 0..coeffs(a.n()+b.n(),2){let v=c[i/256*256+(i%16)*16+(i%256)/16]as u64+carry;
        carry=v/100;z+=(v%100)*POW10[digits as usize];digits+=2;
        if digits>=9{out.push((z%B)as u32);z/=B;digits-=9;}}
    assert_eq!(carry,0);if z!=0{out.push(z as u32)}Big::new(out)
}
#[cfg(all(target_arch="aarch64",target_os="macos"))]
fn sme_bench(){
    let mut seed=173;let mut a=[0u8;512];let mut b=[0u8;512];
    for i in 0..512{a[i]=rng(&mut seed)as u8;b[i]=rng(&mut seed)as u8;}
    let mut ap=vec![0u8;132*64];let mut bp=vec![0u8;132*256];let mut c=[0u32;1024];
    let start=now();sme_pack(&a,&b,&mut ap,&mut bp);let packed=now();
    assert_eq!(unsafe{gigapi_sme_tile(ap.as_ptr(),bp.as_ptr(),c.as_mut_ptr(),132,1)},64);let done=now();
    let mut expected=[0u32;1024];for i in 0..512{for j in 0..512{expected[i+j]+=a[i]as u32*b[j]as u32;}}
    for i in 0..1024{assert_eq!(c[i/256*256+(i%16)*16+(i%256)/16],expected[i]);}
    let reps=10000;let begin=now();
    unsafe{gigapi_sme_tile(ap.as_ptr(),bp.as_ptr(),c.as_mut_ptr(),132,reps);}
    let end=now();let begin_full=now();
    for _ in 0..1000{sme_pack(core::hint::black_box(&a),&b,&mut ap,&mut bp);unsafe{gigapi_sme_tile(ap.as_ptr(),bp.as_ptr(),c.as_mut_ptr(),132,1);}}
    let end_full=now();
    unsafe{printf(c"SME exact convolution bytes=512 ZA_tiles=4 SVL_bits=512 first_pack=%.9f s first_kernel=%.9f s matrix_only_amortized=%.9f s pack_and_kernel=%.9f s checked_coefficients=1024\n".as_ptr(),packed-start,done-packed,(end-begin)/reps as f64,(end_full-begin_full)/1000.0);}
    for n in [32,48,64,96,100,104,108,112]{
        let a=rand_big(n,&mut seed);let b=rand_big(n,&mut seed);assert_eq!(sme_mul(&a,&b),school(&a,&b));
        SME_ENABLED.store(false,AO::Relaxed);let start=now();for _ in 0..1000{core::hint::black_box(a.mul(core::hint::black_box(&b)));}let mid=now();
        let start_sme=now();for _ in 0..1000{core::hint::black_box(sme_mul(&a,core::hint::black_box(&b)));}let end=now();
        unsafe{printf(c"SME complete multiply limbs=%llu cpu=%.9f s sme=%.9f s\n".as_ptr(),n as u64,(mid-start)/1000.0,(end-start_sme)/1000.0);}
    }
}
// Metal bridge: typed Objective-C messages are isolated here. Shared buffers
// stay owned until command completion; CPU access occurs only before/after
// waitUntilCompleted. The shader uses the same exact Goldilocks reduction.
#[cfg(target_os="macos")]
mod gpu{
    use super::*;type Id=*mut c_void;
    const SHARED_STORAGE:usize=0; // MTLResourceStorageModeShared
    #[repr(C)]struct Size{width:usize,height:usize,depth:usize}
    #[link(name="Metal",kind="framework")]
    unsafe extern "C"{fn MTLCreateSystemDefaultDevice()->Id;}
    #[link(name="Foundation",kind="framework")]
    unsafe extern "C"{}
    #[link(name="objc")]
    unsafe extern "C"{
        fn objc_getClass(s:*const c_char)->Id;fn sel_registerName(s:*const c_char)->Id;
        fn objc_msgSend();fn objc_retain(p:Id)->Id;fn objc_release(p:Id);fn objc_autoreleasePoolPush()->Id;fn objc_autoreleasePoolPop(p:Id);
    }
    macro_rules! msg{($obj:expr,$sel:literal,($($ty:ty=>$arg:expr),*)->$ret:ty)=>{{
        let f:unsafe extern "C" fn(Id,Id,$($ty),*)->$ret=unsafe{core::mem::transmute(objc_msgSend as *const ())};
        unsafe{f($obj,sel_registerName(concat!($sel,"\0").as_ptr().cast()),$($arg),*)}
    }}}
    fn checked(p:Id,error:Id)->Id{
        if p.is_null()&&!error.is_null(){let s=msg!(error,"localizedDescription",()->Id);let c=msg!(s,"UTF8String",()->*const c_char);unsafe{puts(c);}}
        assert!(!p.is_null());p
    }
    const SOURCE:&CStr=cr#"
#include <metal_stdlib>
using namespace metal;
constant ulong P=0xffffffff00000001ul;
inline ulong addm(ulong a,ulong b){return a>=P-b?a-(P-b):a+b;}
inline ulong subm(ulong a,ulong b){return a>=b?a-b:P-(b-a);}
inline ulong mulm(ulong a,ulong b){ulong lo=a*b,hi=mulhi(a,b);lo=lo>=P?lo-P:lo;return addm(subm(lo,hi>>32),(hi&0xfffffffful)*0xfffffffful);}
inline ulong root(device const ulong* t,uint i,uint n){return i<n/2?t[i]:P-t[i-n/2];}
inline ulong iroot(device const ulong* t,uint i,uint n){return i?root(t,n-i,n):1ul;}
kernel void quad_stage(device ulong* a[[buffer(0)]],device const ulong* tw[[buffer(1)]],constant uint* p[[buffer(2)]],uint i[[thread_position_in_grid]]){
    uint n=p[2],cap=p[4],batch=i>>p[8];i&=n/4-1;
    uint k=p[0],q=k/4,j=i&(q-1),at=batch*cap+4*i-3*j,t=j*p[7];
    ulong aa=a[at],bb=a[at+q],cc=a[at+2*q],dd=a[at+3*q];
    if(p[1]){
        bb=t?mulm(bb,iroot(tw,2*t,n)):bb;cc=t?mulm(cc,iroot(tw,t,n)):cc;dd=t?mulm(dd,iroot(tw,3*t,n)):dd;
        ulong u=addm(aa,bb),v=subm(aa,bb),w=addm(cc,dd),z=subm(0ul,mulm(subm(cc,dd),1ul<<48));
        aa=addm(u,w);cc=subm(u,w);bb=addm(v,z);dd=subm(v,z);
        if(k==n){ulong inv=ulong(p[5])|(ulong(p[6])<<32);aa=mulm(aa,inv);bb=mulm(bb,inv);cc=mulm(cc,inv);dd=mulm(dd,inv);}
    }else{
        ulong u=addm(aa,cc),v=subm(aa,cc),w=addm(bb,dd),z=mulm(subm(bb,dd),1ul<<48);
        aa=addm(u,w);bb=subm(u,w);cc=addm(v,z);dd=subm(v,z);
        if(t){bb=mulm(bb,root(tw,2*t,n));cc=mulm(cc,root(tw,t,n));dd=mulm(dd,root(tw,3*t,n));}
    }
    a[at]=aa;a[at+q]=bb;a[at+2*q]=cc;a[at+3*q]=dd;
}
kernel void tile_stage(device ulong* a[[buffer(0)]],device const ulong* tw[[buffer(1)]],constant uint* p[[buffer(2)]],uint gid[[threadgroup_position_in_grid]],uint tid[[thread_index_in_threadgroup]]){
    threadgroup ulong v[1024];uint L=p[0],n=p[2],cap=p[4],groups=1u<<p[8],base=(gid>>p[8])*cap+(gid&(groups-1))*L;
    for(uint j=tid;j<L;j+=256){uint i=base+j;ulong x=a[i];
        if(p[1]){if(p[3]==2)x=mulm(x,x);else{x=mulm(x,a[cap+i]);if(p[3]>=3){ulong y=mulm(a[2*cap+i],a[3*cap+i]);x=p[3]==3?addm(x,y):subm(x,y);}}}
        v[j]=x;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint k=p[1]?2:L,step=p[1]?512:p[7];
    for(uint level=2;level<=L;level*=2){uint h=k/2;
        for(uint i=tid;i<L/2;i+=256){uint j=i&(h-1),at=2*i-j,t=j*step;ulong x=v[at],y=v[at+h];
            if(p[1]){y=t?mulm(y,P-tw[512-t]):y;v[at]=addm(x,y);v[at+h]=subm(x,y);}
            else{v[at]=addm(x,y);ulong d=subm(x,y);v[at+h]=t?mulm(d,tw[t]):d;}
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);k=p[1]?k*2:k/2;step=p[1]?step/2:step*2;
    }
    ulong inv=ulong(p[5])|(ulong(p[6])<<32);
    for(uint j=tid;j<L;j+=256)a[base+j]=p[1]&&L==n?mulm(v[j],inv):v[j];
}
"#;
    // One GPU lane owns one fixed shared arena for the whole computation.
    // Slots start at 0, cap, 2*cap, 3*cap coefficients; logical n may be
    // smaller. A failed reservation leaves the independent CPU job running.
    // Transform scratch and roots allocate once. Command submission and the
    // final owned bigint output still allocate; neither is an arena planner.
    struct Engine{device:Id,queue:Id,quad:Id,tile:Id,arena:Id,roots:Id,root_ptr:*const u64,cap:usize}
    struct Cell(core::cell::UnsafeCell<Option<Engine>>);
    // Engine metadata and roots are immutable after publication. Arena access
    // is under BUSY; init/shutdown run before/after joined arithmetic workers.
    unsafe impl Sync for Cell{}
    static STATE:Cell=Cell(core::cell::UnsafeCell::new(None));
    static BUSY:core::sync::atomic::AtomicBool=core::sync::atomic::AtomicBool::new(false);
    static ENABLED:core::sync::atomic::AtomicBool=core::sync::atomic::AtomicBool::new(false);
    static MIN:AtomicUsize=AtomicUsize::new(1<<14);
    static JOBS:AtomicUsize=AtomicUsize::new(0);
    static CONTENTION:AtomicUsize=AtomicUsize::new(0);
    static GPU_NS:AtomicUsize=AtomicUsize::new(0);
    static IN_FLIGHT:core::sync::atomic::AtomicBool=core::sync::atomic::AtomicBool::new(false);
    static CPU_OVERLAP:AtomicUsize=AtomicUsize::new(0);
    pub fn cpu_transform(){if IN_FLIGHT.load(AO::Relaxed){CPU_OVERLAP.fetch_add(1,AO::Relaxed);}}
    // A retained immutable Metal buffer keeps each CPU view valid, including
    // across nested parallel transforms. No copied root table or heap wrapper.
    pub struct RootView{buffer:Id,p:*const u64,n:usize}
    unsafe impl Send for RootView{}unsafe impl Sync for RootView{}
    impl core::ops::Deref for RootView{type Target=[u64];fn deref(&self)->&[u64]{unsafe{core::slice::from_raw_parts(self.p,self.n)}}}
    impl Drop for RootView{fn drop(&mut self){unsafe{objc_release(self.buffer);}}}
    pub fn cached_roots(n:usize)->Option<RootView>{
        if !ENABLED.load(AO::Acquire){return None}let e=unsafe{(&*STATE.0.get()).as_ref().unwrap()};
        if n<1024||n>e.cap{return None}Some(RootView{buffer:unsafe{objc_retain(e.roots)},p:unsafe{e.root_ptr.add(e.cap-n)},n:n/2})
    }
    fn decimate(src:&[u64],dst:&mut[u64]){
        if dst.len()>=PAR_NTT{let m=dst.len()/2;let(a,b)=dst.split_at_mut(m);let(c,d)=src.split_at(2*m);fork(true,||decimate(c,a),||decimate(d,b));}
        else{for(i,x)in dst.iter_mut().enumerate(){*x=src[2*i];}}
    }
    struct Lease;
    impl Drop for Lease{fn drop(&mut self){BUSY.store(false,AO::Release);}}
    fn reserve(n:usize)->Option<Lease>{
        if !ENABLED.load(AO::Acquire)||n<MIN.load(AO::Relaxed){return None}
        if BUSY.compare_exchange(false,true,AO::Acquire,AO::Relaxed).is_err(){CONTENTION.fetch_add(1,AO::Relaxed);return None}
        Some(Lease)
    }
    fn make_pipeline(device:Id,library:Id,name:&CStr)->Id{
        let class=unsafe{objc_getClass(c"NSString".as_ptr())};let entry=msg!(class,"stringWithUTF8String:",(*const c_char=>name.as_ptr())->Id);
        let function=checked(msg!(library,"newFunctionWithName:",(Id=>entry)->Id),ptr::null_mut());let mut error:Id=ptr::null_mut();
        let state=checked(msg!(device,"newComputePipelineStateWithFunction:error:",(Id=>function,*mut Id=>&mut error)->Id),error);
        unsafe{objc_release(function);}state
    }
    pub fn init(d:usize,force:bool)->bool{
        let p=unsafe{getenv(c"GIGAPI_GPU".as_ptr())};
        let explicit=!p.is_null()&&unsafe{CStr::from_ptr(p)}.to_bytes()==b"1";
        let disabled=!p.is_null()&&unsafe{CStr::from_ptr(p)}.to_bytes()==b"0";
        if !force&&(disabled||(!explicit&&d<10_000_000)){return true}
        let start=now();let pool=unsafe{objc_autoreleasePoolPush()};let device=unsafe{MTLCreateSystemDefaultDevice()};
        if device.is_null(){say(c"Metal device unavailable in this process; using CPU backend");unsafe{objc_autoreleasePoolPop(pool);}return !(force||explicit)}
        assert!(msg!(device,"hasUnifiedMemory",()->bool));
        let cap=(3*d).div_ceil(5).next_power_of_two().clamp(1<<18,1<<26);
        let p=unsafe{getenv(c"GIGAPI_GPU_MIN_LOG".as_ptr())};if !p.is_null(){let mut log=0usize;for &c in unsafe{CStr::from_ptr(p)}.to_bytes(){assert!(c.is_ascii_digit());log=log*10+(c-b'0')as usize;}MIN.store(1<<log.clamp(10,26),AO::Relaxed);}
        let class=unsafe{objc_getClass(c"NSString".as_ptr())};let source=msg!(class,"stringWithUTF8String:",(*const c_char=>SOURCE.as_ptr())->Id);let mut error:Id=ptr::null_mut();
        let library=checked(msg!(device,"newLibraryWithSource:options:error:",(Id=>source,Id=>ptr::null_mut(),*mut Id=>&mut error)->Id),error);
        let quad=make_pipeline(device,library,c"quad_stage");let tile=make_pipeline(device,library,c"tile_stage");
        let queue=checked(msg!(device,"newCommandQueue",()->Id),ptr::null_mut());
        let buffer=|bytes:usize|{assert!(bytes<=msg!(device,"maxBufferLength",()->usize));checked(msg!(device,"newBufferWithLength:options:",(usize=>bytes,usize=>SHARED_STORAGE)->Id),ptr::null_mut())};
        let arena=buffer(4*cap*8);let roots=buffer(cap*8);let rp=msg!(roots,"contents",()->*mut u64);
        // Compact root bank: row n begins at cap-n and has n/2 entries.
        // Generate the largest once; each smaller row decimates its predecessor.
        // Both CPU and GPU read these same contiguous, immutable rows.
        let all=unsafe{core::slice::from_raw_parts_mut(rp,cap)};
        fill_twiddles(&mut all[..cap/2],mpow(7,(P-1)/cap as u64),1);
        let mut n=cap;while n>1024{let next=n/2;let(a,b)=all.split_at_mut(cap-next);decimate(&a[cap-n..cap-n+n/2],&mut b[..next/2]);n=next;}
        unsafe{*STATE.0.get()=Some(Engine{device,queue,quad,tile,arena,roots,root_ptr:rp,cap});objc_release(library);objc_autoreleasePoolPop(pool);}
        ENABLED.store(true,AO::Release);
        unsafe{printf(c"gpu_init=%.6f s shared_arena_bytes=%llu root_bytes=%llu fixed_slot_capacity=%llu min_transform=%llu\n".as_ptr(),now()-start,(4*cap*8)as u64,(cap*8)as u64,cap as u64,MIN.load(AO::Relaxed)as u64);fflush(ptr::null_mut());}true
    }
    fn encode(e:&Engine,encoder:Id,n:usize,batches:usize,mode:u32,inverse:bool){
        let inv=mpow(n as u64,P-2);let mut leaf=n;while leaf>1024{leaf/=4;}
        let stage=|k:usize,local:bool|{
            let params=[k as u32,inverse as u32,n as u32,mode,e.cap as u32,inv as u32,(inv>>32)as u32,if local{1024/k}else{n/k}as u32,if local{(n/k).trailing_zeros()}else{(n/4).trailing_zeros()}];
            msg!(encoder,"setComputePipelineState:",(Id=>if local{e.tile}else{e.quad})->());
            msg!(encoder,"setBuffer:offset:atIndex:",(Id=>e.arena,usize=>0,usize=>0)->());
            msg!(encoder,"setBuffer:offset:atIndex:",(Id=>e.roots,usize=>(e.cap-if local{1024}else{n})*8,usize=>1)->());
            msg!(encoder,"setBytes:length:atIndex:",(*const c_void=>params.as_ptr().cast(),usize=>36,usize=>2)->());
            let threads=if local{batches*n/k*256}else{batches*n/4};
            msg!(encoder,"dispatchThreads:threadsPerThreadgroup:",(Size=>Size{width:threads,height:1,depth:1},Size=>Size{width:256,height:1,depth:1})->());
            msg!(encoder,"memoryBarrierWithScope:",(usize=>1)->());
        };
        if inverse{stage(leaf,true);let mut k=leaf*4;while k<=n{stage(k,false);k*=4;}}
        else{let mut k=n;while k>1024{stage(k,false);k/=4;}stage(leaf,true);}
    }
    fn execute(inputs:&[&Big],d:u32,n:usize,mode:u32,out:usize,signed:bool)->Option<Big>{
        let _lease=reserve(n)?;let e=unsafe{(&*STATE.0.get()).as_ref().unwrap()};if n>e.cap{return None}
        assert!(n.is_power_of_two()&&n>=1024);
        let pair=|a:&Big,b:&Big|{assert!(length(a.n(),b.n(),d)<=n);bound(a.n(),b.n(),d)};
        if mode==2{assert!(pair(inputs[0],inputs[0])<P as u128);}
        else if mode==1{assert!(pair(inputs[0],inputs[1])<P as u128);}
        else{assert!(2*(pair(inputs[0],inputs[1])+pair(inputs[2],inputs[3]))<P as u128);}
        let pool=unsafe{objc_autoreleasePoolPush()};let p=msg!(e.arena,"contents",()->*mut u64);
        for(i,a)in inputs.iter().enumerate(){
            // Every coefficient is written once: packed data, then padding.
            // No zero-initialization followed by overwriting the same data.
            let slot=unsafe{core::slice::from_raw_parts_mut(p.add(i*e.cap),n)};
            pack(a,slot,d);slot[coeffs(a.n(),d)..].fill(0);
        }
        let command=checked(msg!(e.queue,"commandBuffer",()->Id),ptr::null_mut());let encoder=checked(msg!(command,"computeCommandEncoder",()->Id),ptr::null_mut());
        encode(e,encoder,n,inputs.len(),0,false);
        // Pointwise products are fused into the inverse tile's shared-memory
        // loads. Spectrum intermediates never return to CPU or a temp buffer.
        encode(e,encoder,n,1,mode,true);msg!(encoder,"endEncoding",()->());
        msg!(command,"commit",()->());IN_FLIGHT.store(true,AO::Release);
        // Other fork/join branches remain productive on CPU/SME while this
        // lane waits. They never wait for the GPU arena reservation.
        msg!(command,"waitUntilCompleted",()->());IN_FLIGHT.store(false,AO::Release);assert_eq!(msg!(command,"status",()->usize),4);
        let begin=msg!(command,"GPUStartTime",()->f64);let end=msg!(command,"GPUEndTime",()->f64);
        GPU_NS.fetch_add(((end-begin)*1e9)as usize,AO::Relaxed);JOBS.fetch_add(1,AO::Relaxed);
        let x=unpack_digits(unsafe{core::slice::from_raw_parts(p,n)},1,d,out,signed);
        unsafe{objc_autoreleasePoolPop(pool);}Some(x)
    }
    pub fn multiply(a:&Big,b:&Big,d:u32,n:usize)->Option<Big>{
        if core::ptr::eq(a,b){execute(&[a],d,n,2,a.n()*2,false)}else{execute(&[a,b],d,n,1,a.n()+b.n(),false)}
    }
    pub fn fused(a:&Big,b:&Big,c:&Big,e:&Big,d:u32,n:usize,same:bool,out:usize)->Option<Big>{execute(&[a,b,c,e],d,n,if same{3}else{4},out,true)}
    pub fn shutdown(){
        if !ENABLED.swap(false,AO::AcqRel){return}
        assert!(!BUSY.swap(true,AO::AcqRel));
        if let Some(e)=unsafe{(&mut *STATE.0.get()).take()}{unsafe{for p in [e.arena,e.roots,e.quad,e.tile,e.queue,e.device]{objc_release(p);}}}
        unsafe{printf(c"gpu_jobs=%llu cpu_fallbacks_while_gpu_lane_busy=%llu cpu_transforms_while_gpu_command_outstanding=%llu GPU_execution=%.6f s\n".as_ptr(),JOBS.load(AO::Relaxed)as u64,CONTENTION.load(AO::Relaxed)as u64,CPU_OVERLAP.load(AO::Relaxed)as u64,GPU_NS.load(AO::Relaxed)as f64*1e-9);fflush(ptr::null_mut());}
        BUSY.store(false,AO::Release);
    }
    pub fn test(){
        let min=MIN.swap(1024,AO::Relaxed);let mut seed=771;
        let cap=unsafe{(&*STATE.0.get()).as_ref().unwrap().cap};
        for n in [8192,32768,262144,cap]{
            let view=cached_roots(n).unwrap();let mut expected=vec![0u64;n/2];fill_twiddles(&mut expected,mpow(7,(P-1)/n as u64),1);assert_eq!(&*view,expected.as_slice());
        }
        let a=rand_big(32768,&mut seed);let b=rand_big(16384,&mut seed);
        ENABLED.store(false,AO::Release);let expected=a.mul(&b);ENABLED.store(true,AO::Release);
        MIN.store(cap*2,AO::Relaxed);assert_eq!(a.mul(&b),expected);MIN.store(1024,AO::Relaxed);
        for n in [128,256,1024,32768,65536]{
            let a=rand_big(n,&mut seed);let b=rand_big(n/2,&mut seed);let l=length(a.n(),b.n(),3);
            ENABLED.store(false,AO::Release);let expected=ntt_mul_digits(&a,&b,3);let square=a.square();ENABLED.store(true,AO::Release);
            assert_eq!(multiply(&a,&b,3,l).unwrap(),expected);
            assert_eq!(multiply(&a,&a,3,length(n,n,3)).unwrap(),square);
        }
        for n in [128,256,1024,8192,32768]{
            let a=rand_big(n+1,&mut seed);let b=rand_big(n+1,&mut seed);let c=rand_big(n,&mut seed);let e=rand_big(n,&mut seed);
            for same in [false,true]{ENABLED.store(false,AO::Release);let p=a.mul(&b);let q=c.mul(&e);let expected=if same{p.add(&q)}else{p.sub(&q)};ENABLED.store(true,AO::Release);
                assert_eq!(fused(&a,&b,&c,&e,3,length(n+1,n+1,3),same,2*n+3).unwrap(),expected);}
        }
        MIN.store(min,AO::Relaxed);say(c"GPU arena products, squares and signed fused convolutions passed");
    }
    pub fn bench(){
        if !init(1_000_000,true){return}let min=MIN.swap(1024,AO::Relaxed);let mut seed=719;
        // Compare complete products, including packing and carry recovery.
        // The library, shared arena and root table are initialized separately.
        for size in [8192,32768,65536]{
            let a=rand_big(size,&mut seed);let b=rand_big(size,&mut seed);let d=choose(size,size);let n=length(size,size,d);
            ENABLED.store(false,AO::Release);let start=now();let expected=a.mul(&b);let cpu=now()-start;ENABLED.store(true,AO::Release);
            let mut times=[0.0f64;4];for v in &mut times{let start=now();let x=multiply(&a,&b,d,n).unwrap();*v=now()-start;assert_eq!(x,expected);}
            unsafe{printf(c"Metal complete product limbs=%llu transform=%llu CPU=%.6f s GPU_first=%.6f s GPU_warm=%.6f,%.6f,%.6f s all_limbs_checked=1\n".as_ptr(),size as u64,n as u64,cpu,times[0],times[1],times[2],times[3]);fflush(ptr::null_mut());}
        }
        MIN.store(min,AO::Relaxed);
    }

}
fn run(argc:c_int,argv:*const *const c_char)->c_int{
    init_threads();
    if argc<2||argc>3{say(c"usage: gigapi DIGITS [OUTPUT_FILE] | test | bench-kernels | bench-memory");return 1}
    let arg=unsafe{CStr::from_ptr(*argv.add(1))}.to_bytes();if arg==b"test"{selftest();return 0}
    if arg==b"bench-kernels"{kernel_bench();return 0}
    if arg==b"bench-memory"{bandwidth_bench();return 0}
    #[cfg(all(target_arch="aarch64",target_os="macos"))]
    if arg==b"bench-sme"{sme_bench();return 0}
    #[cfg(target_os="macos")]
    if arg==b"bench-metal"{gpu::bench();return 0}
    #[cfg(target_os="macos")]
    if arg==b"test-gpu"{if !gpu::init(1_000_000,true){return 4}gpu::test();selftest();return 0}
    let series=arg==b"sum";
    if series&&argc!=3{say(c"usage: gigapi sum DIGITS");return 1}
    let digits=if series{unsafe{CStr::from_ptr(*argv.add(2))}.to_bytes()}else{arg};
    let mut d=0usize;for &c in digits{if !c.is_ascii_digit(){return 1}let Some(v)=d.checked_mul(10).and_then(|v|v.checked_add((c-b'0')as usize))else{return 1};d=v;}
    if d==0||d>1_000_000_000{say(c"require 1..1000000000 digits; large runs are unvalidated and may exhaust RAM");return 1}
    if d>100_000_000{say(c"warning: above 100 million digits, peak memory and execution remain unvalidated");}
    #[cfg(target_os="macos")]
    if !gpu::init(d,false){return 4}
    if series{sum_only(d);return 0}
    let Some(text)=pi(d)else{say(c"certificate inconclusive; increase GUARD and term margin");return 2};
    unsafe{printf(c"certified prefix: %.*s\n".as_ptr(),text.len().min(82)as c_int,text.as_ptr().cast::<c_char>());fflush(ptr::null_mut());}
    if argc==3{let s=now();let file=unsafe{fopen(*argv.add(2),c"wb".as_ptr())};if file.is_null(){say(c"output open failed");return 3}let wrote=unsafe{fwrite(text.as_ptr().cast(),1,text.len(),file)};let close=unsafe{fclose(file)};if wrote!=text.len()||close!=0{say(c"output write failed");return 3}unsafe{printf(c"file_write=%.6f s\n".as_ptr(),now()-s);}}
    0
}
#[unsafe(no_mangle)]pub extern "C" fn main(argc:c_int,argv:*const *const c_char)->c_int{
    let status=run(argc,argv);
    #[cfg(target_os="macos")]gpu::shutdown();
    if SME_ENABLED.load(AO::Relaxed){unsafe{printf(c"sme_multiplications=%llu\n".as_ptr(),SME_JOBS.load(AO::Relaxed)as u64);}}
    status
}
