plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "com.warpgrid.android"
    compileSdk = 35
    ndkVersion = "27.2.12479018"

    defaultConfig {
        applicationId = "com.warpgrid.android"
        minSdk = 29
        targetSdk = 35
        versionCode = 1
        versionName = "0.8.5"

        ndk {
            abiFilters += listOf("arm64-v8a")
        }

        externalNativeBuild {
            cmake {
                arguments += listOf(
                    "-DANDROID_STL=c++_static",
                    "-DWARPGRID_ENABLE_VULKAN=ON",
                    "-DWARPGRID_ARM64_MARCH=-march=armv8.2-a+dotprod+fp16+i8mm"
                )
            }
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "3.22.1"
        }
    }

    packaging {
        jniLibs {
            // Required so LiteRT's NPU dispatch loader can find libLiteRtDispatch_GoogleTensor.so in nativeLibraryDir.
            useLegacyPackaging = true
        }
    }
}

kotlin {
    compilerOptions {
        jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17)
    }
}

dependencies {
    implementation("androidx.core:core-ktx:1.15.0")
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("com.google.ai.edge.litertlm:litertlm-android:0.21.0")
    implementation("com.google.ai.edge.litert:litert-npu-runtime-google-tensor:2.4.1")
    testImplementation("junit:junit:4.13.2")
}
