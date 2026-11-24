/* Fast path for valid act requests. Unsupported forms fall back to Python's JSON parser. */
#include <ctype.h>
#include <math.h>
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *ws(const char *p) { while(*p && isspace((unsigned char)*p)) p++;return p; }
static const char *string_end(const char *p) {
    if(*p!='"') return NULL;
    for(p++;*p;p++) {
        if(*p=='\\') { if(!p[1]) return NULL;p++; }
        else if(*p=='"') return p+1;
        else if((unsigned char)*p<32) return NULL;
    }
    return NULL;
}
static const char *value_end(const char *p) {
    p=ws(p);
    if(*p=='"') return string_end(p);
    if(*p=='[' || *p=='{') {
        int depth=0;
        for(;*p;p++) {
            if(*p=='"') { p=string_end(p);if(!p)return NULL;p--; }
            else if(*p=='[' || *p=='{') depth++;
            else if(*p==']' || *p=='}') { if(--depth==0)return p+1; }
        }
        return NULL;
    }
    const char *q=p;
    while(*q && *q!=',' && *q!='}' && *q!=']' && !isspace((unsigned char)*q)) q++;
    return q>p?q:NULL;
}
static int key_is(const char *p,const char *end,const char *key) {
    size_t n=strlen(key);return end-p==(ptrdiff_t)(n+2) && memcmp(p+1,key,n)==0;
}

int parse_act(const char *line,double *obs,int64_t *id_span) {
    const char *p=ws(line);if(*p++!='{')return 0;
    int protocol=0,op=0,has_id=0,has_obs=0;
    while(*(p=ws(p)) && *p!='}') {
        const char *key=p,*end=string_end(p);if(!end)return 0;
        p=ws(end);if(*p++!=':')return 0;p=ws(p);
        if(key_is(key,end,"observation")) {
            if(*p++!='[')return 0;
            for(int i=0;i<585;i++) {
                p=ws(p);char *q;double v=strtod(p,&q);
                if(q==p || !isfinite(v))return 0;
                obs[i]=v;p=ws(q);
                if(*p++!=(i==584?']':','))return 0;
            }
            has_obs=1;
        } else {
            const char *v=p,*q=value_end(v);if(!q)return 0;
            if(key_is(key,end,"protocol")) protocol=q-v==19 && memcmp(v,"\"tokamak-policy/v1\"",19)==0;
            else if(key_is(key,end,"op")) op=q-v==5 && memcmp(v,"\"act\"",5)==0;
            else if(key_is(key,end,"request_id")) {
                id_span[0]=v-line;id_span[1]=q-line;has_id=1;
            }
            p=q;
        }
        p=ws(p);if(*p==',')p++;else if(*p!='}')return 0;
    }
    if(*p++!='}' || *ws(p))return 0;
    return protocol && op && has_id && has_obs;
}

int format_action(const double *action,char *output,int capacity) {
    int written=snprintf(output,capacity,"[");
    for(int i=0;i<12;i++) {
        if(!isfinite(action[i]))return -1;
        int n=snprintf(output+written,capacity-written,i?",%.17g":"%.17g",action[i]);
        if(n<0 || n>=capacity-written)return -1;
        written+=n;
    }
    if(written+2>capacity)return -1;
    output[written++]=']';output[written]=0;
    return written;
}
