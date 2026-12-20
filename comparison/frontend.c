// Build against HexEngine's archived runtime to call its WAV frontend directly.
#define main archived_transcribe_main
#include "cohere2.c"
#undef main
int main(int argc, char **argv) {
    if (argc!=4) return 2;
    static float fb[128*257], window[400];
    FILE *weights=fopen(argv[1],"rb");
    if (!weights || fread(fb,sizeof fb,1,weights)!=1 || fread(window,sizeof window,1,weights)!=1) return 3;
    fclose(weights);
    int frames=0;
    double duration=0;
    float *mel=wav_to_mel(argv[2],fb,window,&frames,&duration,NULL);
    if (!mel || frames<1) return 4;
    FILE *out=fopen(argv[3],"wb");
    if (!out || fwrite(mel,sizeof(float)*128,frames,out)!=(size_t)frames) return 5;
    free(mel);
    return fclose(out)!=0;
}
