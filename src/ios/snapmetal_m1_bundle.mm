#import <Foundation/Foundation.h>

#include <cstdint>
#include <cstring>
#include <dispatch/dispatch.h>
#include <unistd.h>

extern "C" int snapmetal_m1_run_for_service(uint32_t service_port);

@interface _MTLDevice : NSObject
@end

@interface NativeAdrenoMetalDevice : _MTLDevice
- (id)initWithAcceleratorPort:(unsigned)port;
@end

@implementation NativeAdrenoMetalDevice

- (id)initWithAcceleratorPort:(unsigned)port {
    self = [super init];
    if (!self || !port) {
        return nil;
    }

    // Execute the M1 Adreno 750 hardware self-tests once from backboardd without
    // claiming an incomplete MTLDevice (returns nil so system keeps running safely).
    const char* prog = getprogname();
    if (prog && std::strcmp(prog, "backboardd") == 0) {
        static dispatch_once_t once_token;
        dispatch_once(&once_token, ^{
            (void)snapmetal_m1_run_for_service(static_cast<uint32_t>(port));
        });
    }
    return nil;
}

@end
