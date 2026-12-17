#import <React/RCTBridgeModule.h>

@interface RCT_EXTERN_MODULE(ArtifactService, NSObject)

RCT_EXTERN_METHOD(fetchArtifact:(NSString *)url
                  sha256:(NSString *)sha256
                  byteSize:(double)byteSize
                  credentialOrigin:(NSString *)credentialOrigin
                  token:(NSString *)token
                  resolver:(RCTPromiseResolveBlock)resolve
                  rejecter:(RCTPromiseRejectBlock)reject)

@end
