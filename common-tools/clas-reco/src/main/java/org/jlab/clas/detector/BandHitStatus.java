package org.jlab.clas.detector;

/** Codec for the short-valued BAND::hits.status field. */
public final class BandHitStatus {
    private static final int EVALUATED_OFFSET = 100;

    private BandHitStatus() {}

    /** Keep the reconstruction classification in the tens place and the selection in the units place. */
    public static short encode(int classification, int selection) {
        if (classification < 0 || classification > 3 || selection < 0 || selection > 2) {
            throw new IllegalArgumentException("Invalid BAND hit classification or selection digit");
        }
        return (short) (EVALUATED_OFFSET + 10 * classification + selection);
    }

    /** Decode either an original status or an evaluated status. */
    public static int classification(int status) {
        return selection(status) < 0 ? status : (status - EVALUATED_OFFSET) / 10;
    }

    /** Return -1 for an original status, 0 for a nonselected row, or 1/2 for the selected row. */
    public static int selection(int status) {
        if (status < EVALUATED_OFFSET || status > EVALUATED_OFFSET + 32 || status % 10 > 2) {
            return -1;
        }
        return status % 10;
    }
}
