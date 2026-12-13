// Run the speech server on Cloudflare Containers with npm run deploy.
import { Container } from "@cloudflare/containers";
import proxy from "./proxy.js";

export class Speech extends Container {
    defaultPort = 8080;
    sleepAfter = "10m";
    enableInternet = false;

    // The server opens its port only after it loads the model from the image.
    startAndWaitForPorts(port, options, startOptions) {
        return super.startAndWaitForPorts(port, {
            instanceGetTimeoutMS: 30_000,
            portReadyTimeoutMS: 90_000,
            ...options,
        }, startOptions);
    }
}

export default proxy;
